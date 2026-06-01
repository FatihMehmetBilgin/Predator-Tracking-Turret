/*
 * Predator Tracking Turret - Arduino Uno R4 (Muscle)
 * EE 304 Final Project (Project A) - Dramatic Pulse Edition
 */
#include <Servo.h>
// -------------------- PINS --------------------
const int PAN_PIN    = 9;
const int TILT_PIN   = 10;
const int BUZZER_PIN = 7;  
const int LED_STATUS = LED_BUILTIN;

// -------------------- CONFIG --------------------
const unsigned long BAUD                 = 115200;
const unsigned long FAILSAFE_TIMEOUT_MS  = 1000;   
const int           SERVO_PAN_CENTER     = 90;
const int           SERVO_TILT_CENTER    = 90;
const int           MAX_STEP             = 2;      
const int           LOOP_DELAY_MS        = 15;     

// -------------------- STATE --------------------
Servo panServo, tiltServo;
int targetPan   = SERVO_PAN_CENTER;
int targetTilt  = SERVO_TILT_CENTER;
int currentPan  = SERVO_PAN_CENTER;
int currentTilt = SERVO_TILT_CENTER;
int fire        = 0;
unsigned long lastPacketMs = 0;
const int RX_BUF_SIZE = 32;
char rxBuf[RX_BUF_SIZE];
int  rxIdx = 0;

// -------------------- HELPERS --------------------
int stepToward(int cur, int tgt, int step) {
  if (cur < tgt)      return min(cur + step, tgt);
  else if (cur > tgt) return max(cur - step, tgt);
  return cur;
}
void parsePacket(char *s) {
  char *p = strtok(s, ",");
  if (!p) return;
  int pan = atoi(p);
  p = strtok(NULL, ",");
  if (!p) return;
  int tilt = atoi(p);
  p = strtok(NULL, ",");
  if (!p) return;
  int f = atoi(p);
  if (pan  < 0 || pan  > 180) return;
  if (tilt < 0 || tilt > 180) return;
  targetPan    = pan;
  targetTilt   = tilt;
  fire         = (f != 0) ? 1 : 0;
  lastPacketMs = millis();
}
void readSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n') {
      rxBuf[rxIdx] = '\0';
      parsePacket(rxBuf);
      rxIdx = 0;
    } else if (c == '\r') {
    } else {
      if (rxIdx < RX_BUF_SIZE - 1) {
        rxBuf[rxIdx++] = c;
      } else {
        rxIdx = 0;
      }
    }
  }
}
// -------------------- SETUP / LOOP --------------------
void setup() {
  Serial.begin(BAUD);
  pinMode(BUZZER_PIN,  OUTPUT);
  pinMode(LED_STATUS, OUTPUT);
  digitalWrite(BUZZER_PIN, LOW);
  panServo.attach(PAN_PIN);
  tiltServo.attach(TILT_PIN);
  panServo.write(currentPan);
  tiltServo.write(currentTilt);
  lastPacketMs = millis();
}
void loop() {
  readSerial();
  if (millis() - lastPacketMs > FAILSAFE_TIMEOUT_MS) {
    targetPan  = SERVO_PAN_CENTER;
    targetTilt = SERVO_TILT_CENTER;
    fire       = 0;
    digitalWrite(LED_STATUS, (millis() / 250) % 2); 
  } else {
    digitalWrite(LED_STATUS, HIGH);                 
  }
  currentPan  = stepToward(currentPan,  targetPan,  MAX_STEP);
  currentTilt = stepToward(currentTilt, targetTilt, MAX_STEP);
  panServo.write(currentPan);
  tiltServo.write(currentTilt);

  // --- DRAMATİK PULSE (RADAR) SESİ ---
  if (fire == 1) {
    bool on = (millis() % 200) < 80;  
    digitalWrite(BUZZER_PIN, on ? HIGH : LOW);
  } else {
    digitalWrite(BUZZER_PIN, LOW);
  }
  delay(LOOP_DELAY_MS);
}
