import cv2
import mediapipe as mp
import numpy as np
import math

# Inicialización de MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# Configuración para imágenes estáticas
pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)

def calculate_angle_from_landmarks(a, b, c):
    """
    Calcula el ángulo en el punto b formado por a, b y c usando las coordenadas normalizadas (x, y).
    """
    angle = math.degrees(math.atan2(c.y - b.y, c.x - b.x) - math.atan2(a.y - b.y, a.x - b.x))
    if angle < 0:
        angle += 360
    if angle > 180:
        angle = 360 - angle
    return angle

def process_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"No se pudo cargar la imagen desde: {image_path}")
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)
    return image, results

def validar_pose(results, tolerance=15,
                 z_threshold=0.1, x_threshold=0.05,
                 vertical_threshold_frontal=0.18, vertical_threshold_lateral=0.25,
                 knee_angle_threshold_frontal=150, knee_angle_threshold_lateral=160):
    """
    Valida la pose comprobando que:
      - Se detecten los landmarks.
      - Se pueda clasificar la orientación (frontal o lateral).
      - La persona esté de pie (suficiente diferencia vertical entre hombros y caderas).
      - Las rodillas estén extendidas (ángulo promedio cercano a 180°).

    Args:
        results: Salida del procesamiento de MediaPipe Pose.
        tolerance: Ángulo máximo entre el vector torso y la vertical para considerarla erguida.
        z_threshold: Umbral para la diferencia en z entre hombros para clasificar la orientación.
        x_threshold: Umbral para la diferencia en x entre la nariz y el centro de los hombros.
        vertical_threshold_frontal: Diferencia mínima en y (normalizada) entre hombros y caderas en vista frontal.
        vertical_threshold_lateral: Diferencia mínima en y (normalizada) entre hombros y caderas en vista lateral.
        knee_angle_threshold_frontal: Ángulo mínimo aceptable en las rodillas en vista frontal.
        knee_angle_threshold_lateral: Ángulo mínimo aceptable en las rodillas en vista lateral.

    Returns:
        is_upright (bool): True si la persona está erguida (torso casi vertical).
        torso_angle (float): Ángulo entre el vector torso y la vertical.
        orientation (str): "frontal" o "lateral". Si alguna comprobación falla, retorna None para todos.
    """
    if not results.pose_landmarks:
        return None, None, None

    landmarks = results.pose_landmarks.landmark

    # Extraer landmarks clave
    left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
    left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
    right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]
    nose = landmarks[mp_pose.PoseLandmark.NOSE.value]

    # Calcular centros de hombros y caderas (en coordenadas normalizadas)
    center_shoulder = np.array([
        (left_shoulder.x + right_shoulder.x) / 2,
        (left_shoulder.y + right_shoulder.y) / 2,
        (left_shoulder.z + right_shoulder.z) / 2
    ])
    center_hip = np.array([
        (left_hip.x + right_hip.x) / 2,
        (left_hip.y + right_hip.y) / 2,
        (left_hip.z + right_hip.z) / 2
    ])

    # Primero, clasificar la orientación usando diferencias en z y x
    diff_z = abs(left_shoulder.z - right_shoulder.z)
    mid_shoulder_x = (left_shoulder.x + right_shoulder.x) / 2
    diff_x = abs(nose.x - mid_shoulder_x)
    if diff_z < z_threshold and diff_x < x_threshold:
        orientation = "frontal"
    else:
        orientation = "lateral"

    # Establecer umbrales según la orientación
    if orientation == "frontal":
        vertical_threshold = vertical_threshold_frontal
        knee_angle_threshold = knee_angle_threshold_frontal
    else:
        vertical_threshold = vertical_threshold_lateral
        knee_angle_threshold = knee_angle_threshold_lateral

    # Calcular la diferencia vertical entre el centro de hombros y caderas
    vertical_distance = center_hip[1] - center_shoulder[1]
    if vertical_distance < vertical_threshold:
        return None, None, None

    # Calcular el vector torso (2D) y el ángulo con la vertical
    vector_torso = center_hip - center_shoulder
    torso_2d = np.array([vector_torso[0], vector_torso[1]])
    norm_torso = np.linalg.norm(torso_2d)
    if norm_torso == 0:
        return None, None, None

    vertical = np.array([0, 1])
    cos_angle = np.dot(torso_2d, vertical) / (norm_torso * np.linalg.norm(vertical))
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    torso_angle = math.degrees(math.acos(cos_angle))
    is_upright = torso_angle < tolerance

    # Calcular ángulos de rodilla usando los landmarks de cadera, rodilla y tobillo
    left_knee_angle = calculate_angle_from_landmarks(
        landmarks[mp_pose.PoseLandmark.LEFT_HIP.value],
        landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value],
        landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value]
    )
    right_knee_angle = calculate_angle_from_landmarks(
        landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value],
        landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value],
        landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value]
    )
    avg_knee_angle = (left_knee_angle + right_knee_angle) / 2.0

    # Para una persona de pie, se espera que las rodillas estén casi extendidas (ángulo cercano a 180°)
    if avg_knee_angle < knee_angle_threshold:
        return None, None, None

    # Si alguna verificación falla, retorna error
    if not is_upright or orientation not in ["frontal", "lateral"]:
        return None, None, None

    return is_upright, torso_angle, orientation

if __name__ == "__main__":
    #image_path = "medios/frontal.jpg"
    #image_path = "medios/images.jpg"
    #image_path = "medios/download.jpg"
    image_path = "medios/lateral.png"
    image, results = process_image(image_path)
    
    is_upright, torso_angle, orientation = validar_pose(results)
    
    if is_upright is None or orientation is None:
        print("Error: La imagen no cumple con la pose requerida (persona no detectada, no está de pie o pose no identificada).")
    else:
        print(f"La persona está {'erguida' if is_upright else 'no erguida'} (ángulo torso: {torso_angle:.2f}°).")
        print(f"Orientación detectada: {orientation}.")
    
    # Dibujar landmarks para verificación visual
    annotated_image = image.copy()
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            annotated_image,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )
    
    cv2.imshow("Detección de Pose", annotated_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
