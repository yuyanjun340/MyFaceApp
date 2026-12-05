package com.example.facedectappex;

import android.content.Context;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

/**
 * A small persistent registry of enrolled faces: a name plus its SFace feature
 * vector, serialized to a JSON file in internal storage.
 */
public final class FaceStore {

    public static final class Entry {
        public final String name;
        public final float[] feature;

        Entry(String name, float[] feature) {
            this.name = name;
            this.feature = feature;
        }
    }

    public static final class Match {
        public final String name;
        public final double score;

        Match(String name, double score) {
            this.name = name;
            this.score = score;
        }
    }

    private final File file;
    private final List<Entry> entries = new ArrayList<>();

    public FaceStore(Context context) {
        this.file = new File(context.getFilesDir(), "faces.json");
        load();
    }

    public void add(String name, float[] feature) {
        entries.add(new Entry(name, feature));
        save();
    }

    public int size() {
        return entries.size();
    }

    /**
     * Returns the closest enrolled face whose cosine similarity is at least
     * {@code threshold}, or {@code null} if none qualifies.
     */
    public Match bestMatch(float[] query, double threshold) {
        Match best = null;
        for (Entry entry : entries) {
            double score = cosine(query, entry.feature);
            if (best == null || score > best.score) {
                best = new Match(entry.name, score);
            }
        }
        return (best != null && best.score >= threshold) ? best : null;
    }

    private static double cosine(float[] a, float[] b) {
        int n = Math.min(a.length, b.length);
        double dot = 0, normA = 0, normB = 0;
        for (int i = 0; i < n; i++) {
            dot += (double) a[i] * b[i];
            normA += (double) a[i] * a[i];
            normB += (double) b[i] * b[i];
        }
        double denom = Math.sqrt(normA) * Math.sqrt(normB);
        return denom == 0 ? 0 : dot / denom;
    }

    private void load() {
        if (!file.exists()) {
            return;
        }
        try (FileInputStream in = new FileInputStream(file)) {
            byte[] buffer = new byte[(int) file.length()];
            int offset = 0, read;
            while (offset < buffer.length && (read = in.read(buffer, offset, buffer.length - offset)) != -1) {
                offset += read;
            }
            JSONArray array = new JSONArray(new String(buffer, StandardCharsets.UTF_8));
            for (int i = 0; i < array.length(); i++) {
                JSONObject object = array.getJSONObject(i);
                JSONArray features = object.getJSONArray("feature");
                float[] vector = new float[features.length()];
                for (int j = 0; j < vector.length; j++) {
                    vector[j] = (float) features.getDouble(j);
                }
                entries.add(new Entry(object.getString("name"), vector));
            }
        } catch (Exception ignored) {
            // Corrupt or unreadable store: start empty rather than crash.
        }
    }

    private void save() {
        try {
            JSONArray array = new JSONArray();
            for (Entry entry : entries) {
                JSONObject object = new JSONObject();
                object.put("name", entry.name);
                JSONArray features = new JSONArray();
                for (float value : entry.feature) {
                    features.put(value);
                }
                object.put("feature", features);
                array.put(object);
            }
            try (FileOutputStream out = new FileOutputStream(file)) {
                out.write(array.toString().getBytes(StandardCharsets.UTF_8));
            }
        } catch (Exception ignored) {
            // Best-effort persistence; an in-memory entry still works this session.
        }
    }
}
