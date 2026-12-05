package com.example.facedectappex;

import org.opencv.core.Mat;
import org.opencv.objdetect.FaceRecognizerSF;

/**
 * Wraps OpenCV's SFace recognizer: aligns a detected face using its 5
 * landmarks and extracts a 128-d feature vector.
 */
public final class FaceRecognizer {

    private final FaceRecognizerSF recognizer;

    public FaceRecognizer(String modelPath) {
        recognizer = FaceRecognizerSF.create(modelPath, "");
    }

    /**
     * Aligns and crops a detected face (one row of the detector output) into a
     * canonical 112x112 face image.
     */
    public Mat alignCrop(Mat bgr, Mat faceRow) {
        Mat aligned = new Mat();
        recognizer.alignCrop(bgr, faceRow, aligned);
        return aligned;
    }

    /**
     * Extracts the face feature (1x128 CV_32F) from an aligned face image.
     */
    public Mat feature(Mat aligned) {
        Mat feature = new Mat();
        recognizer.feature(aligned, feature);
        return feature;
    }

    public static float[] toFloatArray(Mat feature) {
        int count = (int) (feature.total() * feature.channels());
        float[] values = new float[count];
        feature.get(0, 0, values);
        return values;
    }
}
