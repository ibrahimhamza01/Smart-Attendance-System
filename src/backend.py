# backend.py
import os
import cv2
import numpy as np
import pickle
from keras_facenet import FaceNet
import dlib

MyFaceNet = FaceNet()

def preprocess(img):
    # Detect faces
    faces = MyFaceNet.extract(img, threshold=0.8)

    if len(faces) > 0:
        x, y, width, height = faces[0]['box']
        cv2.rectangle(img, (x, y), (x + width, y + height), (0, 255, 0), 2)  # Draw rectangle around the face
    else:
        return None  # Return None if no face is detected

    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(x1 + width, img.shape[1]), min(y1 + height, img.shape[0])

    face = img[y1:y2, x1:x2]
    face = cv2.resize(face, (160, 160))

    face = np.expand_dims(face, axis=0)
    return face

def generate_and_save_embeddings(directory_path, embeddings_file):
    embeddings_dict = {}  # Dictionary to store embeddings for each image

    # Iterate through each image in the directory and its subdirectories
    for root, dirs, files in os.walk(directory_path):
        if root != directory_path:  # Skip processing for the parent directory
            dir_name = os.path.basename(root)
            if dir_name not in embeddings_dict:
                embeddings_dict[dir_name] = []

            for file in files:
                try:
                    # Attempt to open the file as an image
                    image_path = os.path.join(root, file)
                    img = cv2.imread(image_path)
                    preprocessed_img = preprocess(img)
                    if preprocessed_img is not None:
                        face_emb = MyFaceNet.embeddings(preprocessed_img)
                        embeddings_dict[dir_name].append(face_emb)

                except (IOError, SyntaxError):
                    # Ignore files that are not valid images
                    pass

    # Save the embeddings to a file
    with open(embeddings_file, 'wb') as f:
        pickle.dump(embeddings_dict, f)

    return embeddings_dict

def load_embeddings(embeddings_file):
    with open(embeddings_file, 'rb') as f:
        embeddings_dict = pickle.load(f)
    return embeddings_dict

def embeddings_exist(embeddings_file):
    return os.path.exists(embeddings_file)

def detect_faces_and_find_closest(directory_path, embeddings_dict, threshold=0.8):
    found_faces = []
    for file_name in os.listdir(directory_path):
        image_path = os.path.join(directory_path, file_name)
        test_image = cv2.imread(image_path)
        preprocessed_img = preprocess(test_image)
        if preprocessed_img is not None:
            test_embedding = MyFaceNet.embeddings(preprocessed_img)

            min_difference = float('inf')
            closest_person = None

            for dir_name, embeddings in embeddings_dict.items():
                for emb in embeddings:
                    diff = MyFaceNet.compute_distance(np.ravel(test_embedding), np.ravel(emb))
                    if diff < min_difference and diff < threshold:
                        min_difference = diff
                        closest_person = dir_name

            if closest_person is not None:
                found_faces.append((file_name, closest_person, min_difference))
                # Mark the person as present or absent based on the threshold
                if min_difference < threshold:
                    print(f"{file_name} recognized as {closest_person}")
                    # Here you can add your logic to mark the person as present or absent
                    # For example:
                    # mark_person_present_or_absent(closest_person)
            else:
                print(f"No match found for {file_name}")

    return found_faces

