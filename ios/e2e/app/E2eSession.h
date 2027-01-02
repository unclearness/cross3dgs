#import <UIKit/UIKit.h>

#import "E2eProject.h"
#import "E2eRecorder.h"

NS_ASSUME_NONNULL_BEGIN

// The workspace owns the session. Only UI events cross back to Swift, on
// the main queue. Preview pixels never pass through observable state.
@interface E2eRunState : NSObject
@property(nonatomic, copy) NSString* runID;
@property(nonatomic, copy) NSString* stage;
@property(nonatomic) BOOL busy, canExtract, canMap, canOptimize, canView, canShare;
@end

NS_SWIFT_UI_ACTOR
@protocol E2eDisplay <NSObject>
@property(nonatomic, copy) NSString* status;
@property(nonatomic) float progress;
- (void)refresh:(E2eRunState*)state;
- (void)appendLog:(NSString*)line;
- (void)clearLog;
- (void)alert:(NSString*)title message:(NSString*)message;
@end

NS_SWIFT_UI_ACTOR
@interface E2eSession : NSObject
- (void)startWithDisplay:(id<E2eDisplay>)display surface:(UIImageView*)surface;
- (void)resizeSurface;

@property(nonatomic, readonly) BOOL instantAvailable;
@property(nonatomic, readonly) BOOL flashAvailable;
@property(nonatomic, readonly) NSString* preset;
@property(nonatomic, readonly) NSInteger frameTargetCount;
@property(nonatomic, readonly) NSDictionary<NSString*, id>* optimizationConfig;
@property(nonatomic, readonly) NSDictionary<NSString*, id>* sfmConfig;
- (NSDictionary<NSString*, id>*)defaultsForPreset:(NSString*)preset;
- (void)applyPreset:(NSString*)preset frames:(NSInteger)frames
       optimization:(NSDictionary<NSString*, id>*)optimization sfm:(NSDictionary<NSString*, id>*)sfm;

- (BOOL)refuseWhileRunning;
- (E2eCaptureRecord*)createCapture;
- (void)useCapture:(E2eCaptureRecord*)record result:(nullable E2eCaptureResult*)result;
- (void)importVideoAtPath:(NSString*)path;
- (void)importVideoFromProvider:(NSItemProvider*)provider;
- (NSArray<E2eCaptureRecord*>*)savedCaptures;
- (NSArray<E2eWorkspace*>*)finishedRuns;
- (NSArray<E2eWorkspace*>*)replayInputs;
- (void)openFinishedRun:(E2eWorkspace*)run;
- (void)beginRunFromFrozenReplay:(E2eWorkspace*)source;
- (NSArray<NSURL*>*)shareItems;

- (void)extractFrames;
- (void)runSfm;
- (void)runOptimization;
- (void)cancelStage;
- (void)prepareViewerAndRender;
- (void)resetView;
- (void)dragBy:(CGPoint)delta translating:(BOOL)translating;
- (void)pinch:(CGFloat)scale began:(BOOL)began;
@end

NS_ASSUME_NONNULL_END
