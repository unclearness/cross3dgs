plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val cmakeVersion = "3.31.6"
val sfmJniDir = providers.gradleProperty("sfmJniDir")

android {
    namespace = "org.unclearness.cross3dgs.e2e"
    compileSdk = 36
    ndkVersion = "28.2.13676358"

    defaultConfig {
        // -Pcross3dgsApplicationId / -Pcross3dgsAppLabel install the same build
        // under another package name and launcher label (clock-policy
        // diagnostics); the namespace is unchanged.
        applicationId = project.findProperty("cross3dgsApplicationId") as String?
            ?: "org.unclearness.cross3dgs.e2e"
        manifestPlaceholders["appLabel"] =
            project.findProperty("cross3dgsAppLabel") as String?
                ?: "Cross3DGS Capture-to-View"
        minSdk = 29
        targetSdk = 36
        versionCode = 8
        versionName = "0.9-e2e-launch-preset-budget"
        ndk { abiFilters += "arm64-v8a" }
        externalNativeBuild {
            cmake { arguments += listOf("-DANDROID_STL=c++_static") }
        }
    }
    externalNativeBuild {
        cmake {
            path = file("../app/src/main/cpp/CMakeLists.txt")
            version = cmakeVersion
        }
    }
    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")
            isDebuggable = true
            externalNativeBuild {
                cmake { arguments += "-DCMAKE_BUILD_TYPE=Release" }
            }
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    // libcross3dgs_sfm_jni.so from scripts/build_android_sfm.ps1 (CPU COLMAP
    // SfM, libs/cross3dgs_sfm); built outside Gradle because it needs the
    // vcpkg toolchain.
    sfmJniDir.orNull?.let { directory ->
        sourceSets["main"].jniLibs.srcDir(file(directory))
    }
    lint { disable += "ChromeOsAbiSupport" }
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
    }
}

dependencies {
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.4")
    implementation("com.google.android.material:material:1.12.0")
    implementation("com.google.ar:core:1.49.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")
}

// Gradle only packages this external library. Check it even for incremental
// builds and when -SkipSfmBuild was used in the PowerShell wrapper.
val sdkRoot = androidComponents.sdkComponents.sdkDirectory
val verifySfmJni by tasks.registering(Exec::class) {
    val verifyScript = rootProject.file("../scripts/sfm_artifact.cmake")
    val jniRoot = sfmJniDir.orNull?.let { file(it) }
    doFirst {
        checkNotNull(jniRoot) {
            "E2E builds require -PsfmJniDir=<jniLibs root>. Run scripts/build_android_e2e.ps1."
        }
        val bin = sdkRoot.get().dir("cmake/$cmakeVersion/bin").asFile
        val cmake = bin.resolve("cmake.exe").takeIf { it.isFile } ?: bin.resolve("cmake")
        val library = jniRoot.resolve("arm64-v8a/libcross3dgs_sfm_jni.so")
        commandLine(cmake, "-DSFM_PLATFORM=android", "-DSFM_LIBRARY=$library", "-P", verifyScript)
    }
}
tasks.named("preBuild") { dependsOn(verifySfmJni) }
