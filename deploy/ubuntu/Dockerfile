# Ubuntu 22.04 (Python 3.10 + glibc 2.35) lightweight container for both:
#   1. Standalone Real-Robot Solver (`scripts/real_solver_app.py` + Chrome UI on 127.0.0.1:8766)
#   2. Remote Isaac Sim Bridge Agent (`scripts/robot_agent.py` on 127.0.0.1:8765)
# Safely runs on Ubuntu 20.04 host laptops without upgrading the host OS or touching system Python.
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    gcc \
    libc6-dev \
    libffi-dev \
    libusb-1.0-0 \
    libudev1 \
    libglib2.0-0 \
    libgomp1 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY deploy/ubuntu/requirements-agent.txt /app/deploy/ubuntu/requirements-agent.txt
RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install -r /app/deploy/ubuntu/requirements-agent.txt

COPY config /app/config
COPY src/hebi_isaac/kinematics.py /app/src/hebi_isaac/kinematics.py
COPY src/hebi_isaac/real_hardware.py /app/src/hebi_isaac/real_hardware.py
COPY src/hebi_isaac/realsense_camera.py /app/src/hebi_isaac/realsense_camera.py
COPY src/hebi_isaac/hand_eye_calibration.py /app/src/hebi_isaac/hand_eye_calibration.py
COPY src/hebi_isaac/cube_pose_estimator.py /app/src/hebi_isaac/cube_pose_estimator.py
COPY src/hebi_isaac/manipulator.py /app/src/hebi_isaac/manipulator.py
COPY src/hebi_isaac/remote_protocol.py /app/src/hebi_isaac/remote_protocol.py
COPY src/hebi_isaac/session_recorder.py /app/src/hebi_isaac/session_recorder.py
COPY scripts/robot_agent.py /app/scripts/robot_agent.py
COPY scripts/real_solver_app.py /app/scripts/real_solver_app.py
COPY scripts/make_transition_video.py /app/scripts/make_transition_video.py
COPY scripts/live_camera_web_viewer.py /app/scripts/live_camera_web_viewer.py
COPY scripts/test_real_connection.py /app/scripts/test_real_connection.py
COPY scripts/generate_aruco_marker.py /app/scripts/generate_aruco_marker.py

# Minimal package __init__.py inside container (avoids pulling Isaac Sim / PhysX modules)
RUN printf '"""Minimal Ubuntu Real-Robot package subset."""\n' > /app/src/hebi_isaac/__init__.py

EXPOSE 8765 8766
ENTRYPOINT ["python3", "scripts/robot_agent.py"]
