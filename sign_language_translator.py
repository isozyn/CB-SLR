import cv2
import numpy as np
import tensorflow as tf

# Placeholder for loading your trained model
# Replace 'your_model.h5' with the path to your trained sign language model
MODEL_PATH = 'your_model.h5'

# Load the trained model (update this after you have a model)
def load_model():
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print('Model loaded successfully.')
        return model
    except Exception as e:
        print(f'Error loading model: {e}')
        return None

# Placeholder for preprocessing the frame for prediction
def preprocess_frame(frame):
    # Resize, normalize, and reshape as required by your model
    # Example: resize to 64x64 and normalize
    img = cv2.resize(frame, (64, 64))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img


# Load class labels from file
def load_labels():
    try:
        with open('class_labels.txt', 'r') as f:
            labels = [line.strip() for line in f.readlines()]
        return labels
    except Exception as e:
        print(f'Error loading class labels: {e}')
        return []

def decode_prediction(pred, labels):
    idx = np.argmax(pred)
    if idx < len(labels):
        return labels[idx]
    else:
        return "Unknown"



    model = load_model()
    if model is None:
        print('Exiting due to model load failure.')
        return

    labels = load_labels()
    if not labels:
        print('No class labels found. Exiting.')
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('Cannot open webcam')
        return

    print('Press Q to quit.')
    while True:
        ret, frame = cap.read()
        if not ret:
            print('Failed to grab frame')
            break

        # Preprocess frame for prediction
        processed = preprocess_frame(frame)
        # Predict sign
        pred = model.predict(processed)
        # Decode prediction to English
        text = decode_prediction(pred, labels)

        # Display prediction on frame
        cv2.putText(frame, f'Translation: {text}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow('Sign Language Translator', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def main():
    model = load_model()
    if model is None:
        print('Exiting due to model load failure.')
        return

    labels = load_labels()
    if not labels:
        print('No class labels found. Exiting.')
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('Cannot open webcam')
        return

    print('Press Q to quit.')
    while True:
        ret, frame = cap.read()
        if not ret:
            print('Failed to grab frame')
            break

        # Preprocess frame for prediction
        processed = preprocess_frame(frame)
        # Predict sign
        pred = model.predict(processed)
        # Decode prediction to English
        text = decode_prediction(pred, labels)

        # Display prediction on frame
        cv2.putText(frame, f'Translation: {text}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow('Sign Language Translator', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
