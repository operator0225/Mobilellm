-keep class com.mobilellm.LlmEngine { *; }
-keepclassmembers class com.mobilellm.LlmEngine$GenerationCallback { *; }
-keepclasseswithmembernames class * {
    native <methods>;
}
