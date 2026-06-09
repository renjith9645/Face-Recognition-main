# Face Recognition System

A Python-based Face Recognition System that enables user registration, facial embedding generation, real-time face recognition, and user management. The project uses computer vision and facial feature extraction techniques to identify and authenticate individuals through a webcam or camera feed.

## Features

* User face registration
* Real-time face recognition
* Facial embedding generation
* User deletion and management
* Dataset creation and storage
* Trained model support
* Fast biometric authentication
* Simple and lightweight implementation
* OpenCV-based image processing
* Extensible architecture for security applications

## Project Structure

Face-Recognition-main/

├── dataset/                # Captured face images

├── embeddings/             # Generated face embeddings

├── register_user.py        # Register new users

├── recognize.py            # Real-time recognition

├── delete_user.py          # Remove registered users

├── utils.py                # Utility functions

├── trainer.yml             # Trained recognition model

├── requirements.txt        # Python dependencies

└── .git/                   # Git repository files

## How It Works

1. Register a user using register_user.py.
2. Face images are stored inside the dataset folder.
3. Facial embeddings are generated and saved.
4. The recognition model is trained using collected data.
5. recognize.py performs real-time face recognition.
6. delete_user.py removes users and associated records.

## Requirements

* Python 3.x
* OpenCV
* NumPy
* Face Recognition Library
* dlib
* Webcam or USB Camera

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Register a User

```bash
python register_user.py
```

### Start Face Recognition

```bash
python recognize.py
```

### Delete a User

```bash
python delete_user.py
```

## Applications

* Smart Attendance Systems
* Access Control Systems
* Office Authentication
* Security Monitoring
* Visitor Identification
* Smart Home Security
* Educational Projects
* AI and Computer Vision Research

## Future Enhancements

* Web Dashboard
* Database Integration
* Cloud Synchronization
* Mobile Application Support
* Multi-Camera Recognition
* Face Mask Detection
* Liveness Detection
* AI-Based Analytics

## Author

Renjith M

## License

This project is intended for educational, research, and development purposes.
