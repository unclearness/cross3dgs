#import <UIKit/UIKit.h>

NS_ASSUME_NONNULL_BEGIN

// Process-scoped CLI and telemetry. Console callbacks arrive on the main queue.
@interface TrainingRunner : NSObject
@property(nonatomic, copy, nullable) void (^onLog)(NSString* line);
@property(nonatomic) double screenBrightness;  // Negative leaves brightness unchanged.
- (void)start;
- (void)memoryWarning;
- (void)recordLifecycle:(NSString*)event;
@end

NS_ASSUME_NONNULL_END
