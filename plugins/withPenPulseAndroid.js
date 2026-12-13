const {
  withMainActivity,
  withAndroidColors,
  withAndroidManifest,
  withAndroidStyles,
  withAppBuildGradle,
  withDangerousMod,
  withGradleProperties,
  withProjectBuildGradle,
} = require('@expo/config-plugins');
const fs = require('fs');
const path = require('path');

const PROGUARD_MARKER = '# --- PENPULSE RELEASE KEEP RULES ---';
const PROGUARD_RULES = `
${PROGUARD_MARKER}
# rn-mlkit-ocr uses Java reflection (Class.forName / getMethod) to load Chinese & Latin ML Kit recognizers.
-keep class com.rnmlkitocr.** { *; }
-keep class com.google.mlkit.vision.text.** { *; }
-keep class com.google.mlkit.vision.common.** { *; }
-keepclassmembers class com.google.mlkit.vision.text.** { *; }

# Keep Skia (both 2.x com.reactnative.skia and legacy), Swmansion (Reanimated/Worklets/GestureHandler/common), SafeArea, and Expo Modules JNI/reflection intact
-keep class com.reactnative.skia.** { *; }
-keep class com.shopify.reactnative.skia.** { *; }
-keep class com.swmansion.** { *; }
-keep class com.th3rdwave.safeareacontext.** { *; }
-keep class expo.modules.** { *; }
-keep class com.facebook.react.PackageList { *; }
-dontwarn com.google.mlkit.**
`;

const RELEASE_SIGNING_MARKER = '// --- PENPULSE RELEASE SIGNING ---';
const SHORT_CXX_MARKER = '// --- PENPULSE WINDOWS SHORT CXX STAGING ---';
const SHORT_CXX_SNIPPET = `
${SHORT_CXX_MARKER}
if (System.getProperty("os.name").toLowerCase().contains("windows")) {
    subprojects { subproject ->
        subproject.plugins.withId("com.android.library") {
            if (new File(subproject.projectDir, "CMakeLists.txt").exists()) {
                def androidExt = subproject.extensions.findByName("android")
                if (androidExt != null) {
                    def driveRoot = rootProject.projectDir.toPath().getRoot().toFile()
                    def shortHash = Integer.toHexString(subproject.name.hashCode())
                    androidExt.externalNativeBuild.cmake.buildStagingDirectory = new File(driveRoot, ".p/" + shortHash)
                    androidExt.defaultConfig.externalNativeBuild.cmake.arguments("-DCMAKE_OBJECT_PATH_MAX=240")
                }
            }
        }
    }
}
`;

const SPLASH_LAYER_XML = `<?xml version="1.0" encoding="utf-8"?>
<layer-list xmlns:android="http://schemas.android.com/apk/res/android">
  <item android:drawable="@color/splashscreen_background" />
  <item
    android:width="180dp"
    android:height="180dp"
    android:gravity="center"
    android:drawable="@drawable/penpulse_splash_badge" />
</layer-list>
`;

function withPenPulseAndroid(config) {
  config = withMainActivity(config, cfg => {
    const activity = cfg.modResults;
    const marker = 'class MainActivity : ReactActivity() {';
    if (activity.contents.includes('// PenPulse: start a separate stylus')) return cfg;
    if (!activity.contents.includes(marker) || activity.contents.includes('override fun dispatchTouchEvent')) {
      throw new Error('检查 MainActivity 的手写笔事件入口后再生成 Android 工程');
    }
    const input = fs.readFileSync(path.join(__dirname, 'pen-input.kt.txt'), 'utf8');
    activity.contents = activity.contents.replace('import android.os.Build', 'import android.view.MotionEvent\nimport android.os.Build')
      .replace(marker, marker + '\n' + input + '\n');
    return cfg;
  });
  // 1. AndroidManifest: allow LAN/self-hosted HTTP backend (BYOK/Ollama), disable auto-backup of local API key
  config = withAndroidManifest(config, (cfg) => {
    const manifest = cfg.modResults.manifest;
    const app = manifest.application?.[0];
    if (app && app.$) {
      app.$['android:usesCleartextTraffic'] = 'true';
      app.$['android:allowBackup'] = 'false';
    }
    if (Array.isArray(manifest['uses-permission'])) {
      const hasNetworkState = manifest['uses-permission'].some(
        (item) => item?.$?.['android:name'] === 'android.permission.ACCESS_NETWORK_STATE',
      );
      if (!hasNetworkState) {
        manifest['uses-permission'].push({
          $: { 'android:name': 'android.permission.ACCESS_NETWORK_STATE' },
        });
      }
    }
    return cfg;
  });

  // 2. Brand colors matching PenPulse ink-green & warm math paper
  config = withAndroidColors(config, (cfg) => {
    const resources = cfg.modResults.resources;
    if (resources && Array.isArray(resources.color)) {
      const setColor = (name, val) => {
        const hit = resources.color.find((c) => c?.$?.name === name);
        if (hit) hit._ = val;
        else resources.color.push({ $: { name }, _: val });
      };
      setColor('colorPrimary', '#253F35');
      setColor('splashscreen_background', '#F7FAF8');
    }
    return cfg;
  });

  // 3. Splash screen theme: centered non-stretched PenPulse badge on warm paper background
  config = withAndroidStyles(config, (cfg) => {
    const styles = cfg.modResults.resources?.style;
    if (Array.isArray(styles)) {
      const splashStyle = styles.find((s) => s?.$?.name === 'Theme.App.SplashScreen');
      if (splashStyle && Array.isArray(splashStyle.item)) {
        const bgItem = splashStyle.item.find((it) => it?.$?.name === 'android:windowBackground');
        if (bgItem) {
          bgItem._ = '@drawable/penpulse_splash_layer';
        }
      }
    }
    return cfg;
  });

  // 4. Gradle properties:
  //    - Disable R8 minification/resource shrinking in Release APK so JNI/reflection classes in
  //      Skia 2.x (com.reactnative.skia.*), Worklets, GestureHandler, Expo Modules, and ML Kit are never stripped.
  //    - Restrict ABIs to physical Android devices (armeabi-v7a, arm64-v8a).
  config = withGradleProperties(config, (cfg) => {
    const updates = {
      reactNativeArchitectures: 'armeabi-v7a,arm64-v8a',
      'android.enableMinifyInReleaseBuilds': 'false',
      'android.enableShrinkResourcesInReleaseBuilds': 'false',
      'org.gradle.jvmargs': '-Xmx3072m -XX:MaxMetaspaceSize=768m',
    };
    for (const [key, value] of Object.entries(updates)) {
      const idx = cfg.modResults.findIndex((item) => item.type === 'property' && item.key === key);
      if (idx >= 0) {
        cfg.modResults[idx].value = value;
      } else {
        cfg.modResults.push({ type: 'property', key, value });
      }
    }
    return cfg;
  });

  // 5. App build.gradle: support dedicated Release Keystore via env vars + Windows short CMake staging dir
  config = withAppBuildGradle(config, (cfg) => {
    let src = cfg.modResults.contents;
    if (!src.includes(RELEASE_SIGNING_MARKER)) {
      src = src.replace(
        /signingConfigs\s*\{\s*debug\s*\{[\s\S]*?\}\s*\}/,
        (match) => `${match.slice(0, -1)}
        ${RELEASE_SIGNING_MARKER}
        release {
            def ksPath = System.getenv("PENPULSE_KEYSTORE_PATH") ?: findProperty("PENPULSE_KEYSTORE_PATH")
            if (ksPath) {
                storeFile file(ksPath)
                storePassword(System.getenv("PENPULSE_STORE_PASSWORD") ?: findProperty("PENPULSE_STORE_PASSWORD") ?: "")
                keyAlias(System.getenv("PENPULSE_KEY_ALIAS") ?: findProperty("PENPULSE_KEY_ALIAS") ?: "penpulse")
                keyPassword(System.getenv("PENPULSE_KEY_PASSWORD") ?: findProperty("PENPULSE_KEY_PASSWORD") ?: "")
            } else {
                storeFile file('debug.keystore')
                storePassword 'android'
                keyAlias 'androiddebugkey'
                keyPassword 'android'
            }
        }
    }`,
      );
      src = src.replace(
        /(buildTypes\s*\{[\s\S]*?release\s*\{[\s\S]*?)signingConfig\s+signingConfigs\.debug/,
        '$1signingConfig signingConfigs.release',
      );
      src = src.replace(
        /(buildConfigField\s+"String",\s+"REACT_NATIVE_RELEASE_LEVEL"[^\n]*\n)/,
        `$1
        if (System.getProperty("os.name").toLowerCase().contains("windows")) {
            externalNativeBuild {
                cmake {
                    arguments "-DCMAKE_OBJECT_PATH_MAX=240"
                }
            }
        }
`,
      );
      src = src.replace(
        /(\n\s*signingConfigs\s*\{)/,
        `
    if (System.getProperty("os.name").toLowerCase().contains("windows")) {
        externalNativeBuild {
            cmake {
                buildStagingDirectory = new File(rootProject.projectDir.toPath().getRoot().toFile(), ".p/a")
            }
        }
    }
$1`,
      );
      cfg.modResults.contents = src;
    }
    return cfg;
  });

  // 6. Redirect CMake .cxx staging dir on Windows to prevent Ninja 260-char MAX_PATH failures
  config = withProjectBuildGradle(config, (cfg) => {
    if (!cfg.modResults.contents.includes(SHORT_CXX_MARKER)) {
      cfg.modResults.contents = cfg.modResults.contents.trimEnd() + '\n' + SHORT_CXX_SNIPPET;
    }
    return cfg;
  });

  // 7. Write ProGuard keep rules & copy custom PenPulse splash badge drawable
  config = withDangerousMod(config, [
    'android',
    async (cfg) => {
      const platformRoot = cfg.modRequest.platformProjectRoot;
      const projectRoot = cfg.modRequest.projectRoot;

      const proguardPath = path.join(platformRoot, 'app', 'proguard-rules.pro');
      if (fs.existsSync(proguardPath)) {
        const current = fs.readFileSync(proguardPath, 'utf8');
        if (!current.includes(PROGUARD_MARKER)) {
          fs.writeFileSync(proguardPath, current.trimEnd() + '\n' + PROGUARD_RULES, 'utf8');
        }
      }

      const splashSrc = path.join(projectRoot, 'assets', 'splash-icon.png');
      const drawableDir = path.join(platformRoot, 'app', 'src', 'main', 'res', 'drawable');
      if (fs.existsSync(splashSrc)) {
        fs.mkdirSync(drawableDir, { recursive: true });
        fs.copyFileSync(splashSrc, path.join(drawableDir, 'penpulse_splash_badge.png'));
        fs.writeFileSync(path.join(drawableDir, 'penpulse_splash_layer.xml'), SPLASH_LAYER_XML, 'utf8');
      }
      return cfg;
    },
  ]);

  return config;
}

module.exports = withPenPulseAndroid;
