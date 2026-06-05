import cv2
import cvzone
from cvzone.PlotModule import LivePlot
import mediapipe as mp
import time
import math
import winsound

# Camera setup
cap = cv2.VideoCapture(0)
cap.set(3, 640) 
cap.set(4, 480) 

# MediaPipe Face Mesh Setup
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)

# Graph Setup
plotY = LivePlot(640, 150, [0, 100]) 

# Tracking variables
blink_timestamps = []  
counter = 0 
graph_points = []
status = "Analyzing..."

# --- Landmark Indices ---
# Eye landmarks (Blink)
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145
RIGHT_EYE_TOP = 386
RIGHT_EYE_BOTTOM = 374

# Lips landmarks (Smile / Sad)
LIP_LEFT = 61
LIP_RIGHT = 291
LIP_TOP = 0
LIP_BOTTOM = 17

# Forehead/Eyebrow landmarks (Wrinkles)
FOREHEAD_CENTER = 10     # Maathe ka beech ka point
LEFT_BROW_CENTER = 52    # Left eyebrow ka center
RIGHT_BROW_CENTER = 282  # Right eyebrow ka center

print("🚀 Multimodal Expression Lie Detector Active... Press 'q' to Quit.")

while True:
    success, frame = cap.read()
    if not success:
        print("❌ Camera detect nahi ho raha hai.")
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    current_time = time.time()
    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)
    
    # Base Stress Level
    stress_score = 40 
    expression_text = "Neutral"
    wrinkle_text = "No Wrinkles"
    
    if results.multi_face_landmarks:
        face_landmarks = results.multi_face_landmarks[0]
        
        # 1. SOLID GEOMETRIC MASK (No Dots)
        for connection in mp_face_mesh.FACEMESH_TESSELATION:
            pt1_idx = connection[0]
            pt2_idx = connection[1]
            pt1 = (int(face_landmarks.landmark[pt1_idx].x * w), int(face_landmarks.landmark[pt1_idx].y * h))
            pt2 = (int(face_landmarks.landmark[pt2_idx].x * w), int(face_landmarks.landmark[pt2_idx].y * h))
            cv2.line(frame, pt1, pt2, (0, 0, 0), 1) 
            
        # -----------------------------------------------------------------
        # 2. EYE BLINK DETECTION & FREQUENCY LOGIC
        # -----------------------------------------------------------------
        l_top = face_landmarks.landmark[LEFT_EYE_TOP]
        l_bot = face_landmarks.landmark[LEFT_EYE_BOTTOM]
        r_top = face_landmarks.landmark[RIGHT_EYE_TOP]
        r_bot = face_landmarks.landmark[RIGHT_EYE_BOTTOM]
        
        left_dist = math.hypot((l_top.x - l_bot.x) * w, (l_top.y - l_bot.y) * h)
        right_dist = math.hypot((r_top.x - r_bot.x) * w, (r_top.y - r_bot.y) * h)
        eye_distance = (left_dist + right_dist) / 2
        
        if eye_distance < 5.5: 
            counter += 1
        else:
            if counter >= 1:
                blink_timestamps.append(current_time)
                counter = 0
                
        # 7 seconds ka rolling window for blinks
        blink_timestamps = [t for t in blink_timestamps if current_time - t < 7]
        active_blinks = len(blink_timestamps)
        
        # Blink frequency se base stress adjustment
        if active_blinks > 3:
            stress_score += (active_blinks * 8)
        else:
            stress_score += (active_blinks * 3)

        # -----------------------------------------------------------------
        # 3. SMILE / SAD DETECTION LOGIC
        # -----------------------------------------------------------------
        # Lips ke corners ki coordinates
        p_left = face_landmarks.landmark[LIP_LEFT]
        p_right = face_landmarks.landmark[LIP_RIGHT]
        p_top = face_landmarks.landmark[LIP_TOP]
        p_bot = face_landmarks.landmark[LIP_BOTTOM]
        
        # Smile check: Hothon ke corners ki doori
        lip_width = math.hypot((p_left.x - p_right.x) * w, (p_left.y - p_right.y) * h)
        lip_height = math.hypot((p_top.x - p_bot.x) * w, (p_top.y - p_bot.y) * h)
        
        # Agar hothon ki chaudai badhe toh Smile (Value 53-55 se upar normal cams par smile hoti hai)
        if lip_width > 56:
            expression_text = "Happy / Smile"
            stress_score -= 10  # Smile karne par stress ghat jayega!
        # Agar hoth neeche ki taraf khiche hon (Sad state)
        elif lip_height > 15 and lip_width < 45:
            expression_text = "Sad"
            stress_score += 5   # Sad hone par stress 5% badh jayega (0.5 proportional scale)

        # -----------------------------------------------------------------
        # 4. FOREHEAD WRINKLE DETECTION LOGIC
        # -----------------------------------------------------------------
        f_center = face_landmarks.landmark[FOREHEAD_CENTER]
        lb_center = face_landmarks.landmark[LEFT_BROW_CENTER]
        rb_center = face_landmarks.landmark[RIGHT_BROW_CENTER]
        
        # Maathe ke point aur eyebrows ke center ke beech ki doori
        brow_dist_l = math.hypot((f_center.x - lb_center.x) * w, (f_center.y - lb_center.y) * h)
        brow_dist_r = math.hypot((f_center.x - rb_center.x) * w, (f_center.y - rb_center.y) * h)
        avg_brow_dist = (brow_dist_l + brow_dist_r) / 2
        
        # Jab hum maathe par jhurriyan (wrinkles) laate hain, brows upar sikudti hain aur distance kam ho jata hai
        # (Threshold 42 se kam hona wrinkles dikhata hai)
        if avg_brow_dist < 42:
            wrinkle_text = "Wrinkles Detected"
            stress_score += 15  # Wrinkles par stress upar se 1.5% ya 15 point badhega
            
        # Stress level limits set karna (0 se 100 ke beech)
        stress_score = max(0, min(100, int(stress_score)))
        graph_points.append(stress_score)
        
        # Verdict decision
        if stress_score > 70:
            status = "HIGH STRESS / LIE DETECTED"
            color = (0, 0, 255) # Red
            winsound.Beep(1300, 100) 
        else:
            status = "NORMAL / TRUTH"
            color = (0, 255, 0) # Green

        # UI Visual Text Displays
        cv2.putText(frame, f"Expression: {expression_text}", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, f"Forehead: {wrinkle_text}", (30, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)
        cv2.putText(frame, f"Stress Level: {stress_score}%", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame, f"Verdict: {status}", (30, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    else:
        cv2.putText(frame, "NO FACE DETECTED", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        stress_score = 40
        graph_points.append(stress_score)

    # 5. LIVE GRAPH UPDATE WITH ALL METRICS
    imgPlot = plotY.update(stress_score)
    imgStack = cvzone.stackImages([frame, imgPlot], 1, 1)
    cv2.imshow("Cyberpunk Lie Detector Dashboard", imgStack)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
