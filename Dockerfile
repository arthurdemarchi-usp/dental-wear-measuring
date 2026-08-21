FROM python:3.8-slim

ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies for Open3D and other libraries
RUN apt-get update && apt-get install -y \
    libosmesa6-dev \
    libgl1-mesa-dev \
    libglu1-mesa-dev \
    libxrandr2 \
    libxss1 \
    libxcursor1 \
    libxcomposite1 \
    libasound2 \
    libxi6 \
    libxtst6 \
    libgtk-3-0 \
    libgomp1 \
    libgl1 \
    libgomp1 \
    # libtbb2 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 2. install the required Python packages
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --ignore-installed \
    open3d[headless]==0.17.0 \
    openpyxl==3.1.2 \
    pymeshlab==2022.2.post3 \
    statsmodels==0.14.0 \
    triangle==20220202 \
    tqdm \
    qc-procrustes \
    trimesh \
    "pyglet<2"
     
RUN pip install "scipy<1.9.0"

# install additional dependencies for headless rendering
RUN apt-get update && apt-get install -y \
    xvfb \
    && rm -rf /var/lib/apt/lists/*

ENV MESA_GL_VERSION_OVERRIDE=4.5
ENV PYOPENGL_PLATFORM=osmesa
ENV LIBGL_ALWAYS_INDIRECT=1
ENV OPEN3D_USE_SYSTEM_LIBGL=1
ENV MPLBACKEND=Agg
ENV OPEN3D_LOG_LEVEL=ERROR
ENV MESA_LOADER_DRIVER_OVERRIDE=i965
ENV MESA_NO_ERROR=1
ENV PYOPENGL_PLATFORM=osmesa
ENV OPEN3D_RENDER_BACKEND=OSMESA
ENV PYOPENGL_PLATFORM=egl

CMD ["/bin/bash"]
