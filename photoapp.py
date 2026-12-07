import cv2 , time , numpy as np
import mediapipe as mp
H=mp.solutions.hands
TIP=H.HandLandmark
ids={
    "thumb":TIP.THUMB_TIP,
    "index":TIP.INDEX_FINGER_TIP,
    "middle":TIP.MIDDLE_FINGER_TIP,
    "ring":TIP.RING_FINGER_TIP,
    "pinky":TIP.PINKY_TIP
}
hands=H.Hands(min_detection_confidence=0.7,min_tracking_confidence=0.7)
draw=mp.solutions.drawing_utils
pairs={"middle":("SEPIA","NEGATIVE"),"ring":("BLUR","GLITCH"),"pinky":("EDGE","CARTOON")}
st={k:0 for k in pairs}
cur="SEPIA"
DEB,CAP,TT,TP=0.6,1.2,30,20
#DEB:Delay between changes;CAP:Capture Cooldown;TT:Finger touch detection tolerance;TP:Pinch detection tolerance
la=lc=0
pinch_on=False
MAIN,POP="GESTURE CONTROLLED PHOTO APPLICATION","CAPTURED (ESC / CLOSE TO RESUME)"
paused=False
freeze=False
SEPIA_M=np.array([
    [0.393, 0.769, 0.189],
    [0.349, 0.686, 0.168],
    [0.272, 0.534, 0.131]
])




def apply(img,t):
    if t=="SEPIA":
        return np.clip(cv2.transform(img,SEPIA_M),0,255).astype(np.uint8)
    if t=="NEGATIVE":
        return cv2.bitwise_not(img)
    if t=="BLUR":
        return cv2.GaussianBlur(img,(15,15),0)
    if t=="GLITCH":
        h,w=img.shape[:2]
        r,g,b=img[:,:,2],img[:,:,1],img[:,:,0]
        return cv2.merge([np.roll(b,-int(0.02*w),1),g,np.roll(r,int(0.04*w),1)])
    if t=="EDGE":
        return cv2.Canny(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),80,160)
    if t=="CARTOON":
        gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        gray=cv2.medianBlur(gray,5)
        edges=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY,9,9)
        color=cv2.bilateralFilter(img,9,250,250)
        return cv2.bitwise_and(color,color,mask=edges)
    return img
cap=cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()
cv2.namedWindow(MAIN,cv2.WINDOW_NORMAL)
while True:
    if paused:
        cv2.imshow(MAIN,freeze)
        k=cv2.waitKey(50) & 0xFF
        if k==ord('q'):
            break
        if k==27:
            paused=False
            pinch_on=False
            try:
                cv2.destroyWindow(POP)
            except:
                pass
            continue
        try:
            if cv2.getWindowProperty(POP,cv2.WND_PROP_VISIBLE)<=0:
                paused=False
                pinch_on=False
        except cv2.error:
            paused=False
            pinch_on=False
        continue