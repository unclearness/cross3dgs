#import <UIKit/UIKit.h>

@class ARSession;
NS_ASSUME_NONNULL_BEGIN

@interface E2eCaptureResult : NSObject
@property(nonatomic) long long durationMs;
@property(nonatomic) NSInteger poseCount;
@property(nonatomic) NSInteger sensorCount;
@end

// ARKit capture into a newly created empty capture directory (iOS
// counterpart of ArCaptureActivity). Writes video.mp4, arkit_poses.txt,
// sensors.csv and capture.png once; result is nil when the capture was
// canceled (error nil) or unusable (error set).
typedef NS_ENUM(NSInteger, E2eRecordingPhase) {
    E2eRecordingPhaseReady, E2eRecordingPhaseRecording, E2eRecordingPhaseSaving,
};

NS_SWIFT_UI_ACTOR
@protocol E2eRecordingDisplay <NSObject>
@property(nonatomic, copy) NSString* status;
@property(nonatomic) E2eRecordingPhase phase;
- (nullable UIImage*)captureSnapshot;
- (CGSize)captureSize;
- (void)finishRecording:(nullable E2eCaptureResult*)result message:(nullable NSString*)message;
@end

@interface E2eRecorder : NSObject
- (instancetype)initWithCaptureRoot:(NSString*)captureRoot display:(id<E2eRecordingDisplay>)display;
- (void)attachSession:(ARSession*)session formatLine:(NSString*)formatLine;
- (void)cancelCapture;
- (void)toggleRecording;
@end

NS_ASSUME_NONNULL_END
