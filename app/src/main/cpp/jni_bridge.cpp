#include <jni.h>
#include <string>
#include <memory>
#include <atomic>
#include <thread>
#include <android/log.h>

#include "include/model.h"
#include "include/tokenizer.h"
#include "include/transformer.h"
#include "include/gguf.h"

#define TAG "LlmJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

// ─────────────────────────────────────────────
//  Native state per engine instance
// ─────────────────────────────────────────────
struct NativeEngine {
    std::unique_ptr<Model>     model;
    std::unique_ptr<Tokenizer> tokenizer;
    std::atomic<bool>          stop_flag{false};
    InferConfig                config;
};

static NativeEngine* from_handle(jlong handle) {
    return reinterpret_cast<NativeEngine*>(handle);
}

// ─────────────────────────────────────────────
//  Build Tokenizer from GGUF metadata
// ─────────────────────────────────────────────
static std::unique_ptr<Tokenizer> build_tokenizer(const GGUFFile& gguf) {
    // GGUF stores vocab as tokenizer.ggml.tokens (string array)
    // and scores as tokenizer.ggml.scores (float array).
    // For simplicity we load the first 256K tokens.

    std::vector<std::string> vocab;
    std::vector<float>       scores;

    // The tokens are stored as a GGUF array KV entry.
    // Our parser skips array content, so we use a workaround:
    // build a minimal 256-byte fallback tokenizer for now.
    // Production code should parse the array properly.
    //
    // Fallback: single-byte UTF-8 tokens for basic ASCII.
    vocab.reserve(256 + 3);
    scores.reserve(256 + 3);

    // Special tokens
    vocab.push_back("<unk>"); scores.push_back(0.0f);   // 0
    vocab.push_back("<s>");   scores.push_back(0.0f);   // 1 = BOS
    vocab.push_back("</s>");  scores.push_back(0.0f);   // 2 = EOS

    for (int i = 0; i < 256; ++i) {
        char buf[8];
        snprintf(buf, sizeof(buf), "<0x%02X>", i);
        vocab.push_back(buf);
        scores.push_back((float)i);
    }
    // ▁ (space prefix)
    vocab.push_back("\xe2\x96\x81"); scores.push_back(1.0f);

    return std::make_unique<Tokenizer>(vocab, scores);
}

// ─────────────────────────────────────────────
//  JNI exports
//  Class: com.mobilellm.LlmEngine
// ─────────────────────────────────────────────
extern "C" {

JNIEXPORT jlong JNICALL
Java_com_mobilellm_LlmEngine_nativeCreate(
        JNIEnv* env, jobject /*thiz*/,
        jstring model_path,
        jint    max_seq,
        jint    n_threads,
        jfloat  temperature,
        jfloat  top_p,
        jint    top_k) {
    const char* path = env->GetStringUTFChars(model_path, nullptr);
    LOGI("nativeCreate: path=%s max_seq=%d threads=%d", path, max_seq, n_threads);

    auto* eng = new NativeEngine();
    try {
        eng->model = Model::load(path, max_seq);
        eng->tokenizer = build_tokenizer(*eng->model->gguf());
        eng->config.n_threads    = n_threads;
        eng->config.temperature  = temperature;
        eng->config.top_p        = top_p;
        eng->config.top_k        = top_k;
        eng->config.max_new_tokens = max_seq;
        eng->config.use_prefetch = true;
    } catch (const std::exception& e) {
        LOGE("Load error: %s", e.what());
        env->ThrowNew(env->FindClass("java/lang/RuntimeException"), e.what());
        delete eng;
        env->ReleaseStringUTFChars(model_path, path);
        return 0;
    }

    env->ReleaseStringUTFChars(model_path, path);
    return reinterpret_cast<jlong>(eng);
}

JNIEXPORT void JNICALL
Java_com_mobilellm_LlmEngine_nativeGenerate(
        JNIEnv* env, jobject /*thiz*/,
        jlong   handle,
        jstring prompt_str,
        jint    max_new_tokens,
        jobject callback) {
    NativeEngine* eng = from_handle(handle);
    if (!eng) return;

    const char* prompt_c = env->GetStringUTFChars(prompt_str, nullptr);
    std::string prompt(prompt_c);
    env->ReleaseStringUTFChars(prompt_str, prompt_c);

    eng->stop_flag.store(false);
    eng->config.max_new_tokens = max_new_tokens;

    // Get Java callback method
    jclass   cb_class  = env->GetObjectClass(callback);
    jmethodID on_token = env->GetMethodID(cb_class, "onToken", "(Ljava/lang/String;)Z");
    jmethodID on_done  = env->GetMethodID(cb_class, "onDone",  "()V");
    jmethodID on_error = env->GetMethodID(cb_class, "onError", "(Ljava/lang/String;)V");

    // Keep a global ref so the callback is valid across threads
    jobject cb_ref = env->NewGlobalRef(callback);

    // Run inference on a background thread (JNI thread)
    std::thread([eng, prompt, cb_ref, on_token, on_done, on_error](JavaVM* jvm) {
        JNIEnv* jenv = nullptr;
        jvm->AttachCurrentThread(&jenv, nullptr);

        try {
            generate(*eng->model, *eng->tokenizer, prompt, eng->config,
                     [&](const std::string& tok) -> bool {
                         jstring jstr = jenv->NewStringUTF(tok.c_str());
                         jboolean cont = jenv->CallBooleanMethod(cb_ref, on_token, jstr);
                         jenv->DeleteLocalRef(jstr);
                         return cont == JNI_TRUE;
                     },
                     eng->stop_flag);
            jenv->CallVoidMethod(cb_ref, on_done);
        } catch (const std::exception& e) {
            jstring jerr = jenv->NewStringUTF(e.what());
            jenv->CallVoidMethod(cb_ref, on_error, jerr);
            jenv->DeleteLocalRef(jerr);
        }

        jenv->DeleteGlobalRef(cb_ref);
        jvm->DetachCurrentThread();
    }, [env]() -> JavaVM* {
        JavaVM* jvm = nullptr;
        env->GetJavaVM(&jvm);
        return jvm;
    }()).detach();
}

JNIEXPORT void JNICALL
Java_com_mobilellm_LlmEngine_nativeStop(
        JNIEnv* /*env*/, jobject /*thiz*/, jlong handle) {
    NativeEngine* eng = from_handle(handle);
    if (eng) eng->stop_flag.store(true);
}

JNIEXPORT void JNICALL
Java_com_mobilellm_LlmEngine_nativeDestroy(
        JNIEnv* /*env*/, jobject /*thiz*/, jlong handle) {
    NativeEngine* eng = from_handle(handle);
    if (eng) {
        eng->stop_flag.store(true);
        delete eng;
        LOGI("Engine destroyed");
    }
}

JNIEXPORT jstring JNICALL
Java_com_mobilellm_LlmEngine_nativeMemStats(
        JNIEnv* env, jobject /*thiz*/, jlong handle) {
    NativeEngine* eng = from_handle(handle);
    if (!eng) return env->NewStringUTF("{}");

    const ModelParams& p = eng->model->params();
    char buf[512];
    snprintf(buf, sizeof(buf),
             "{\"vocab\":%d,\"layers\":%d,\"embd\":%d,\"kv_heads\":%d,"
             "\"max_seq\":%d,\"arena_perm_mb\":%.1f}",
             p.n_vocab, p.n_layers, p.n_embd, p.n_kv_heads,
             eng->model->max_seq(),
             MemoryArena::get().perm_bytes() / 1e6f);
    return env->NewStringUTF(buf);
}

} // extern "C"
