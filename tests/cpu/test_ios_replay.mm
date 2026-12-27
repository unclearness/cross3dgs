// Build the same Foundation-only workspace code as the iPhone capture app.
#import "E2eProject.h"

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
    NSDictionary* sfm = E2eSfmConfig(nil);
    Require([sfm[@"mapper"] isEqual:@"incremental"] && [sfm[@"matching"] isEqual:@"sequential"],
            @"New SfM settings");
    NSDictionary* alt = E2eSfmConfig(@{@"mapper" : @"global", @"matching" : @"exhaustive"});
    Require([alt[@"mapper"] isEqual:@"global"] && [alt[@"matching"] isEqual:@"exhaustive"],
            @"Saved SfM settings changed");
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
