#import <UIKit/UIKit.h>

#import "E2eViewController.h"

@interface E2eAppDelegate : UIResponder <UIApplicationDelegate>
@end

@implementation E2eAppDelegate
@end

@interface E2eSceneDelegate : UIResponder <UIWindowSceneDelegate>
@property(strong, nonatomic) UIWindow* window;
@end

@implementation E2eSceneDelegate
- (void)scene:(UIScene*)scene
        willConnectToSession:(UISceneSession*)session
                     options:(UISceneConnectionOptions*)connectionOptions {
    if (![scene isKindOfClass:UIWindowScene.class]) return;
    self.window = [[UIWindow alloc] initWithWindowScene:(UIWindowScene*)scene];
    self.window.rootViewController = [[E2eViewController alloc] init];
    [self.window makeKeyAndVisible];
}
@end

int main(int argc, char* argv[]) {
    @autoreleasepool {
        return UIApplicationMain(argc, argv, nil, NSStringFromClass([E2eAppDelegate class]));
    }
}
