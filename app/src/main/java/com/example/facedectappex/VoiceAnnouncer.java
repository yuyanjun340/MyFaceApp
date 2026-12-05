package com.example.facedectappex;

import android.content.Context;
import android.os.SystemClock;
import android.speech.tts.TextToSpeech;

import java.util.Locale;

/**
 * Speaks short voice prompts with the system TextToSpeech engine. Repeated
 * calls are debounced so a face that stays in view does not trigger the same
 * prompt every frame.
 */
public final class VoiceAnnouncer {

    private static final long COOLDOWN_MS = 3000;

    private TextToSpeech tts;
    private boolean ready;
    private String pending;
    private long lastSuccessMs = -COOLDOWN_MS;

    public VoiceAnnouncer(Context context) {
        tts = new TextToSpeech(context.getApplicationContext(), status -> {
            if (status != TextToSpeech.SUCCESS || tts == null) {
                return;
            }
            int result = tts.setLanguage(Locale.SIMPLIFIED_CHINESE);
            if (result == TextToSpeech.LANG_MISSING_DATA
                    || result == TextToSpeech.LANG_NOT_SUPPORTED) {
                tts.setLanguage(Locale.getDefault());
            }
            ready = true;
            if (pending != null) {
                String text = pending;
                pending = null;
                speakInternal(text);
            }
        });
    }

    /** Plays "人脸识别成功", at most once every few seconds. */
    public void speakSuccess() {
        long now = SystemClock.elapsedRealtime();
        if (now - lastSuccessMs < COOLDOWN_MS) {
            return;
        }
        lastSuccessMs = now;
        speak("人脸识别成功");
    }

    private void speak(String text) {
        if (!ready) {
            pending = text;
            return;
        }
        speakInternal(text);
    }

    private void speakInternal(String text) {
        if (tts == null) {
            return;
        }
        tts.speak(text, TextToSpeech.QUEUE_FLUSH, null,
                "face_prompt_" + SystemClock.elapsedRealtime());
    }

    public void shutdown() {
        if (tts != null) {
            tts.stop();
            tts.shutdown();
            tts = null;
        }
    }
}
