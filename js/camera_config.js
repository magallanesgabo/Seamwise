// Configuración de la cámara para alta calidad
const cameraConfig = {
    // Resolución objetivo (Full HD)
    TARGET_WIDTH: 1920,
    TARGET_HEIGHT: 1080,
    
    // Calidad de imagen (0-1)
    IMAGE_QUALITY: 0.95,
    
    // Configuración de la cámara
    constraints: {
        video: {
            facingMode: 'user',
            width: { ideal: 1920 },
            height: { ideal: 1080 },
            frameRate: { ideal: 30, min: 25 }
        }
    },
    
    // Opciones de Pose
    poseOptions: {
        modelComplexity: 1,
        smoothLandmarks: true,
        minDetectionConfidence: 0.5,
        minTrackingConfidence: 0.5
    }
};

// Función para capturar imagen en alta calidad
function captureHighQualityImage(videoElement, fileName) {
    const canvas = document.createElement('canvas');
    canvas.width = cameraConfig.TARGET_WIDTH;
    canvas.height = cameraConfig.TARGET_HEIGHT;
    const ctx = canvas.getContext('2d');
    
    // Dibujar la imagen en el canvas con la resolución objetivo
    ctx.drawImage(videoElement, 0, 0, canvas.width, canvas.height);
    
    // Crear enlace de descarga
    const link = document.createElement('a');
    link.download = `${fileName}_${Date.now()}.jpg`;
    link.href = canvas.toDataURL('image/jpeg', cameraConfig.IMAGE_QUALITY);
    link.click();
    
    return link.href; // Retornar el data URL para uso posterior si es necesario
}
