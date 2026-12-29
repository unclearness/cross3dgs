cmake_minimum_required(VERSION 3.28)
set(CMAKE_OSX_DEPLOYMENT_TARGET "15.0" CACHE STRING "Minimum iOS version")
project(SceneTests LANGUAGES Swift)
set(CMAKE_Swift_LANGUAGE_VERSION 6)
set(CROSS_3DGS_IOS_BUNDLE_ID "org.unclearness.cross3dgs" CACHE STRING "Installed training app ID")
set(CROSS_3DGS_IOS_TEAM "" CACHE STRING "Apple Development Team ID")

add_library(SceneTests MODULE SceneTests.swift)
set_target_properties(SceneTests PROPERTIES
    BUNDLE TRUE
    BUNDLE_EXTENSION xctest
    XCODE_PRODUCT_TYPE com.apple.product-type.bundle.ui-testing
    XCODE_ATTRIBUTE_GENERATE_INFOPLIST_FILE YES
    XCODE_ATTRIBUTE_PRODUCT_BUNDLE_IDENTIFIER "${CROSS_3DGS_IOS_BUNDLE_ID}.tests"
    XCODE_ATTRIBUTE_CODE_SIGN_STYLE Automatic
    XCODE_ATTRIBUTE_DEVELOPMENT_TEAM "${CROSS_3DGS_IOS_TEAM}")
