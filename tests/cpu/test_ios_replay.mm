// Build the same Foundation-only workspace code as the iPhone capture app.
#import "E2eProject.h"
#include "E2ePipeline.h"

#include <cstdint>
#include <cstdio>
#include <fstream>

namespace {

void Require(BOOL ok, NSString* message) {
    if (!ok) [NSException raise:@"TestFailure" format:@"%@", message];
}

void WriteText(NSString* path, NSString* text) {
    Require([text writeToFile:path atomically:YES encoding:NSUTF8StringEncoding error:nil], path);
}

void ExpectRefusal(E2eWorkspace* source, E2eWorkspace* dest) {
    @try {
        [dest reuseRegistrationFrom:source];
    } @catch (NSException* exception) {
        Require([exception.name isEqual:@"E2eReplay"] || [exception.name isEqual:@"E2eWorkspace"],
                exception.description);
        return;
    }
    Require(NO, @"Unexpected replay of an invalid registration");
}

void CheckLaunchDefaults() {
    NSDictionary* legacy = @{@"optimization_config" : @{@"iterations" : @3000}};
    NSDictionary* saved = @{@"optimization_config" : @{@"trainer" : @"instantgs"}};
    Require([E2eLaunchTrainer(nil, nil, NO, YES) isEqual:@"instantgs"], @"New capture default");
    Require([E2eLaunchTrainer(nil, nil, NO, NO) isEqual:@"cross3dgs"], @"Build without InstantGS");
    Require([E2eLaunchTrainer(legacy, nil, NO, YES) isEqual:@"cross3dgs"], @"Legacy project changed");
    Require([E2eLaunchTrainer(saved, nil, NO, YES) isEqual:@"instantgs"], @"Saved trainer changed");
    Require([E2eLaunchTrainer(nil, nil, YES, YES) isEqual:@"cross3dgs"], @"Explicit preset or speed mode");
    Require([E2eLaunchTrainer(saved, @"cross3dgs", NO, YES) isEqual:@"cross3dgs"], @"Explicit trainer");
    Require([E2eLaunchTrainer(legacy, @"InstantGS", YES, YES) isEqual:@"instantgs"], @"Trainer before preset");
    NSDictionary* sfm = E2eLaunchSfm(nil, NO);
    Require([sfm[@"backend"] isEqual:@"colmap"] && [sfm[@"mapper"] isEqual:@"incremental"] &&
            [sfm[@"matching"] isEqual:@"sequential"],
            @"COLMAP-only build");
    Require([E2eLaunchSfm(legacy, YES) isEqual:sfm], @"Legacy capture changed backend");
    Require([E2eLaunchSfm(@{@"sfm_config" : sfm}, YES) isEqual:sfm], @"Saved COLMAP changed");
    NSDictionary* alt = E2eSfmConfig(@{@"mapper" : @"global", @"matching" : @"exhaustive"});
    Require([alt[@"mapper"] isEqual:@"global"] && [alt[@"matching"] isEqual:@"exhaustive"],
            @"Saved SfM settings changed");
    NSDictionary* flash = E2eLaunchSfm(nil, YES);
    Require([flash[@"backend"] isEqual:@"flashsfm"] && [flash[@"matching"] isEqual:@"auto"] &&
            [flash[@"preset"] isEqual:@"fastest"],
            @"FlashSfM default matching");
    Require([E2eSfmConfig(@{@"backend" : @"flashsfm"}) isEqual:flash],
            @"Earlier FlashSfM runs should use Fastest");
    Require(!sfm[@"preset"], @"COLMAP must not acquire a FlashSfM preset");
    Require([E2eLaunchSfm(@{@"sfm_config" : flash}, NO) isEqual:flash], @"Saved backend changed");
    NSDictionary* training = @{@"trainer" : @"instantgs", @"iterations" : @999,
        @"gaussian_capacity" : @2400000, @"density_strategy" : @"instantgs", @"sh_degree" : @3};
    NSDictionary* config = E2ePipelineConfig(24, training, @"demo", 2048, YES, flash);
    Require([config[@"sfm_backend"] isEqual:@"flashsfm"] &&
            [config[@"sfm_preset"] isEqual:@"fastest"] &&
            [config[@"sfm_match_features"] isEqual:@"2048"] &&
            [config[@"sfm_mapper"] isEqual:@"global"] &&
            [config[@"sfm_sequential_overlap"] isEqual:@"unused"] &&
            [config[@"sfm_pairing"] isEqual:@"exhaustive_le_1000_pairs_else_vote_and_grow"],
            @"Unexpected FlashSfM pipeline metadata");
    NSDictionary* fine = E2eSfmConfig(@{@"backend" : @"flashsfm", @"preset" : @"fine",
                                        @"matching" : @"sequential", @"shared_intrinsics" : @NO});
    NSDictionary* savedFine = E2eLaunchSfm(@{@"sfm_config" : fine}, YES);
    NSDictionary* fineConfig = E2ePipelineConfig(60, training, @"demo", 2048, YES, savedFine);
    Require([fineConfig[@"sfm_preset"] isEqual:@"fine"] &&
            [fineConfig[@"sfm_match_features"] isEqual:@"4096"] &&
            [fineConfig[@"sfm_pairing"] isEqual:@"sequential"] &&
            ![savedFine[@"shared_intrinsics"] boolValue] &&
            [fineConfig[@"optimizer_iterations"] isEqual:@"999"],
            @"Fine must survive replay without changing the trainer or pairing");
    Require(!E2ePipelineConfig(60, training, @"demo", 2048, YES, sfm)[@"sfm_preset"],
            @"Unexpected preset in COLMAP metadata");
}

void CheckMemoryBudget() {
    using cross3dgs_ios::InstantCapacityForCapture;
    constexpr uint64_t available = 3033282120ull;
    const auto capacity = InstantCapacityForCapture(1920, 1440, 60, 2000000, 8388608, available);
    Require(capacity >= 1000000 && capacity < 1600000 && capacity % 256 == 0,
            @"1920x1440 capture must fit the iPhone 12 Pro budget");
    Require(InstantCapacityForCapture(1297, 840, 24, 2000000, 8388608, available) >= 1920000,
            @"Small scenes should keep capacity");
    Require(InstantCapacityForCapture(1920, 1440, 60, 2400000, 16777216, 6ull << 30) == 2400000,
            @"Unnecessary reduction on a larger device");
    Require(InstantCapacityForCapture(1920, 1440, 60, 100000, 8388608, available) == 100000,
            @"Overrode a smaller user capacity");
    Require(!InstantCapacityForCapture(1920, 1440, 60, 2000000, 8388608, 1ull << 30),
            @"Insufficient memory must stop before allocating");
}

void CheckReplay(NSString* root) {
    E2eWorkspace* source = [E2eWorkspace openInRunsRoot:root runId:@"original"];
    auto newRun = ^{ return [E2eWorkspace openInRunsRoot:root runId:E2eUniqueId(@"test")]; };
    NSMutableDictionary* manifest = E2eNewManifest(@"original", @"full", 8, @{}, E2eSfmConfig(nil), @{});
    // Minimal COLMAP image records with no tracks.
    {
        std::ofstream stream([source.trainingSparse stringByAppendingPathComponent:@"images.bin"].fileSystemRepresentation,
                             std::ios::binary);
        uint64_t count = 8;
        stream.write(reinterpret_cast<const char*>(&count), sizeof(count));
        for (int index = 0; index < 8; ++index) {
            NSString* name = [NSString stringWithFormat:@"frame_%d.jpg", index];
            const char zeros[64] = {};
            stream.write(zeros, sizeof(zeros));
            stream << name.UTF8String << '\0';
            stream.write(zeros, sizeof(uint64_t));
            WriteText([source.trainingImages stringByAppendingPathComponent:name], name);
        }
    }
    for (NSString* file in @[ @"cameras.bin", @"points3D.bin" ]) {
        WriteText([source.trainingSparse stringByAppendingPathComponent:file], file);
    }
    WriteText(source.framePriorsFile, @"priors");
    WriteText([source.output stringByAppendingPathComponent:@"splat.ply"], @"existing model");
    WriteText(source.videoFile, @"existing recording");
    for (NSString* stage in @[ @"extract", @"sfm" ]) {
        NSString* path = [source.screenshotsDir stringByAppendingPathComponent:[stage stringByAppendingString:@".png"]];
        WriteText(path, stage);
        manifest[@"screenshots"][stage] = [source relative:path];
    }
    manifest[@"stage"] = @"complete";
    manifest[@"registered_images"] = @8;
    manifest[@"artifact_sha256"] = [source inventory];
    [source saveManifest:manifest];
    E2eWorkspace* copy = newRun();
    NSDictionary* previous = [copy reuseRegistrationFrom:source];
    Require([previous isEqual:manifest], @"Returned the wrong source manifest");
    NSDictionary* copied = [copy inventory];
    Require(copied.count == 14 && !E2eDirectoryHasFiles(copy.output) && !E2eDirectoryHasFiles(copy.captureDir),
            @"Expected 8 images, 3 model files, priors and 2 screenshots");
    for (NSString* name in copied) {
        Require([copied[name] isEqual:manifest[@"artifact_sha256"][name]], name);
    }
    ExpectRefusal(source, copy);
    Require([manifest isEqual:[source loadManifest]] && [[source inventory] isEqual:manifest[@"artifact_sha256"]],
            @"Source was modified");

    manifest[@"stage"] = @"optimize";
    [source saveManifest:manifest];
    ExpectRefusal(source, newRun());
    manifest[@"stage"] = @"complete";
    manifest[@"registered_images"] = @9;
    [source saveManifest:manifest];
    ExpectRefusal(source, newRun());
    manifest[@"registered_images"] = @8;
    [source saveManifest:manifest];
    WriteText(source.framePriorsFile, @"changed");
    ExpectRefusal(source, newRun());
    WriteText(source.framePriorsFile, @"priors");
    WriteText([source.trainingImages stringByAppendingPathComponent:@"frame_7.jpg"], @"changed");
    ExpectRefusal(source, newRun());
}

}  // namespace

int main() {
    @autoreleasepool {
        NSString* root = [NSTemporaryDirectory() stringByAppendingPathComponent:E2eUniqueId(@"cross3dgs")];
        if (![NSFileManager.defaultManager createDirectoryAtPath:root withIntermediateDirectories:NO
                                                    attributes:nil error:nil]) return 1;
        @try {
            CheckLaunchDefaults();
            CheckMemoryBudget();
            CheckReplay(root);
        } @catch (NSException* exception) {
            std::fprintf(stderr, "%s\n", exception.description.UTF8String);
            return 1;
        } @finally {
            [NSFileManager.defaultManager removeItemAtPath:root error:nil];
        }
    }
    return 0;
}
