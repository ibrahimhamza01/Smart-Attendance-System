import os   
import dlib
import streamlit as st
import cv2
import numpy as np
import plotly.graph_objects as go
import pandas as pd
from PIL import Image
import backend
import io
import warnings

# Set page title and favicon
st.set_page_config(page_title="Smart Attendance System", page_icon=":bar_chart:")
# Suppress warnings
warnings.filterwarnings("ignore")
# Display title
st.title("Smart Attendance System")

# Load banner image
banner_image = Image.open("banner.png")

# Display banner image
st.image(banner_image, use_column_width=True)

# Function to load embeddings data with caching
@st.cache(allow_output_mutation=True)
def load_embeddings():
    embeddings_file = 'embeddings.pkl'
    directory_path = "DL_Dataset/"
    if backend.embeddings_exist(embeddings_file):
        return backend.load_embeddings(embeddings_file)
    else:
        return backend.generate_and_save_embeddings(directory_path, embeddings_file)


# Function to detect and crop faces
def detect_and_crop_faces(image, output_dir, person_name):
    # Empty the output directory before placing new data
    for filename in os.listdir(output_dir):
        file_path = os.path.join(output_dir, filename)
        try:
            if os.path.isfile(file_path):
                os.unlink(file_path)
        except Exception as e:
            print(e)

    # Convert image to numpy array
    image_np = np.array(image)

    # Use the image directly instead of reading from a file
    if image_np is None:
        st.error("Error loading image")
        return

    # Initialize dlib face detector
    detector = dlib.get_frontal_face_detector()

    # Resize the image for detection
    resized_image = cv2.resize(image_np, (0, 0), fx=1.5, fy=1.5)

    # Convert the image to grayscale for dlib
    gray_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2GRAY)

    # Detect faces in the grayscale image
    faces = detector(gray_image)

    # Crop and save each face
    for i, face in enumerate(faces):
        x1, y1, x2, y2 = face.left(), face.top(), face.right(), face.bottom()
        # Extend the box coordinates
        x1, y1 = max(0, int(x1 * (1/1.5)) - 10), max(0, int(y1 * (1/1.5)) - 10)
        x2, y2 = min(int(x2 * (1/1.5)) + 10, image_np.shape[1]), min(int(y2 * (1/1.5)) + 10, image_np.shape[0])
        cropped_face = image_np[y1:y2, x1:x2]
        face_filename = os.path.join(output_dir, f"{person_name}_{i}.png")
        cv2.imwrite(face_filename, cropped_face)

    st.success(f"{len(faces)} face(s) found and saved for {person_name} in {output_dir}")

# Function to display present and absent students table
def display_present_absent_students_table(found_faces, total_datasets):
    # Get the names of present students
    present_students_names = [name for _, name, _ in found_faces]
    present_count = len(present_students_names)
    
    # Calculate the number of absent students
    absent_count = total_datasets - present_count

    # Ensure both arrays have the same length
    max_len = max(len(present_students_names), absent_count)
    present_students_names.extend([''] * (max_len - len(present_students_names)))
    # Generate absent students list
    absent_students_names = [name for name in os.listdir(directory_path) if name not in present_students_names]

    # Ensure both arrays have the same length
    absent_students_names.extend([''] * (max_len - len(absent_students_names)))

    # Create DataFrame
    data = {
        'Present': present_students_names,
        'Absent': absent_students_names
    }
    present_absent_students = pd.DataFrame(data)

    # Display DataFrame
    st.table(present_absent_students)

# Function to display pie chart
def display_pie_chart(found_faces, total_datasets):
    # Get the names of present students
    present_students_names = [name for _, name, _ in found_faces]
    present_count = len(present_students_names)
    
    # Calculate the number of absent students
    absent_count = total_datasets - present_count

    # Pie chart data
    labels = ['Present', 'Absent']
    sizes = [present_count, absent_count]
    colors = ['#66b3ff', '#ff9999']

    # Plot pie chart
    fig = go.Figure(data=[go.Pie(labels=labels, values=sizes, hole=.3, marker=dict(colors=colors, line=dict(color='#000000', width=2)))])
    fig.update_traces(textinfo='value', hoverinfo='label+value', textfont_size=20)
    fig.update_layout(title='Distribution of Present and Absent Students')
    
    # Display pie chart
    st.plotly_chart(fig, use_container_width=True)


uploaded_file = st.sidebar.file_uploader("Upload an image:", type=["jpg", "jpeg", "png"])

# Define directory path globally
directory_path = "DL_Dataset/"

if uploaded_file is not None:
    # Load embeddings data
    embeddings_dict = load_embeddings()

    # Read uploaded image
    image = np.array(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(image, -1)

    # Display uploaded image
    st.sidebar.image(image, caption='Uploaded Image', use_column_width=True)

    # Detect and crop faces from the uploaded image
    detect_and_crop_faces(image, "faces_found", "unknown_person")

    # Recognize faces
    found_faces = backend.detect_faces_and_find_closest("faces_found", embeddings_dict)
    total_datasets = len(os.listdir("DL_Dataset/"))

    # Sidebar buttons
    option = st.sidebar.radio("Select Option", ("View Table", "View Chart"))

    if option == "View Table":
        # Display present and absent students table
        display_present_absent_students_table(found_faces, total_datasets)
    elif option == "View Chart":
        # Display pie chart
        display_pie_chart(found_faces, total_datasets)

# Suppress warnings
warnings.filterwarnings("ignore")
