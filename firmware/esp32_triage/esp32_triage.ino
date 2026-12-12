/*
 * ESP32 Edge Scoring & Triage Co-Processor
 * AI-Based Ovarian Tumor Classification System (BEC785)
 *
 * Hardware required: Bare ESP32 DevKit (uses onboard LED on GPIO 2, no external parts)
 * Transport: USB Serial @ 115200 baud (JSON line protocol)
 * Dependencies: None (uses built-in Arduino core only)
 */

#include <Arduino.h>
#include <math.h>
#include <stdlib.h>

#ifndef LED_BUILTIN
#define LED_BUILTIN 2
#endif

static const int STATUS_LED_PIN = LED_BUILTIN;
static const unsigned long SERIAL_BAUD = 115200;

// 0 = Benign (off), 1 = Early (slow), 2 = Moderate (medium), 3 = Extreme (rapid alert)
int currentAlertLevel = 0;
unsigned long lastBlinkMs = 0;
bool ledState = false;
String serialBuffer = "";

void updateOnboardLed() {
  unsigned long now = millis();
  unsigned long intervalMs = 0;

  switch (currentAlertLevel) {
    case 1: intervalMs = 1000; break; // Stage I: 1s slow blink
    case 2: intervalMs = 350;  break; // Stage II: 350ms medium blink
    case 3: intervalMs = 100;  break; // Stage III/IV: 100ms rapid alert blink
    default:
      if (ledState) {
        ledState = false;
        digitalWrite(STATUS_LED_PIN, LOW);
      }
      return;
  }

  if (now - lastBlinkMs >= intervalMs) {
    lastBlinkMs = now;
    ledState = !ledState;
    digitalWrite(STATUS_LED_PIN, ledState ? HIGH : LOW);
  }
}

bool extractJsonFloat(const String& json, const char* key, float& outVal) {
  String pattern = String("\"") + key + "\"";
  int keyIdx = json.indexOf(pattern);
  if (keyIdx < 0) return false;

  int colonIdx = json.indexOf(':', keyIdx + pattern.length());
  if (colonIdx < 0) return false;

  const char* startPtr = json.c_str() + colonIdx + 1;
  while (*startPtr == ' ' || *startPtr == '\t') {
    startPtr++;
  }

  char* endPtr = nullptr;
  float val = strtof(startPtr, &endPtr);
  if (endPtr == startPtr) return false;

  outVal = val;
  return true;
}

void handleJsonLine(const String& line) {
  if (line.indexOf("\"cmd\"") >= 0 && line.indexOf("\"ping\"") >= 0) {
    char pongBuf[256];
    snprintf(
      pongBuf,
      sizeof(pongBuf),
      "{\"esp32_ok\":true,\"status\":\"ready\",\"chip_model\":\"%s\",\"cpu_freq_mhz\":%lu,\"free_heap_bytes\":%lu,\"alert_level\":%d}",
      ESP.getChipModel(),
      (unsigned long)ESP.getCpuFreqMHz(),
      (unsigned long)ESP.getFreeHeap(),
      currentAlertLevel
    );
    Serial.println(pongBuf);
    return;
  }

  float pBenign = 0.0f;
  float pEarly = 0.0f;
  float pModerate = 0.0f;
  float pExtreme = 0.0f;

  bool hasBenign = extractJsonFloat(line, "benign", pBenign);
  bool hasEarly = extractJsonFloat(line, "early_stage", pEarly);
  bool hasModerate = extractJsonFloat(line, "moderate_stage", pModerate);
  bool hasExtreme = extractJsonFloat(line, "extreme_stage", pExtreme);
  bool hasAny = hasBenign || hasEarly || hasModerate || hasExtreme;

  if (!hasAny) {
    Serial.println("{\"esp32_ok\":false,\"error\":\"invalid_payload\"}");
    return;
  }

  unsigned long tStartUs = micros();

  // Determine top predicted class
  const char* topClass = "benign";
  const char* stageCode = "Stage 0";
  const char* oradsCategory = "O-RADS 2";
  float confidence = pBenign;
  int alertLevel = 0;

  if (pEarly > confidence) {
    confidence = pEarly;
    topClass = "early_stage";
    stageCode = "Stage I";
    oradsCategory = "O-RADS 3";
    alertLevel = 1;
  }
  if (pModerate > confidence) {
    confidence = pModerate;
    topClass = "moderate_stage";
    stageCode = "Stage II";
    oradsCategory = "O-RADS 4";
    alertLevel = 2;
  }
  if (pExtreme > confidence) {
    confidence = pExtreme;
    topClass = "extreme_stage";
    stageCode = "Stage III/IV";
    oradsCategory = "O-RADS 5";
    alertLevel = 3;
  }

  currentAlertLevel = alertLevel;

  // Calibrated Tumor Staging Severity Score (0 - 100), matching backend/predictor.py
  float weightedScore = (pBenign * 8.0f) + (pEarly * 39.5f) + (pModerate * 67.0f) + (pExtreme * 92.0f);
  float score = weightedScore;

  if (alertLevel == 0) {
    score = min(24.0f, max(2.0f, (1.0f - confidence) * 16.0f + weightedScore * 0.7f));
  } else if (alertLevel == 1) {
    score = min(54.0f, max(25.0f, 25.0f + (confidence * 22.0f) + (weightedScore - 39.5f) * 0.3f));
  } else if (alertLevel == 2) {
    score = min(79.0f, max(55.0f, 55.0f + (confidence * 19.0f) + (weightedScore - 67.0f) * 0.25f));
  } else {
    score = min(100.0f, max(80.0f, 80.0f + (confidence * 16.0f) + (weightedScore - 92.0f) * 0.2f));
  }

  float roundedScore = roundf(score * 10.0f) / 10.0f;
  unsigned long elapsedUs = micros() - tStartUs;

  char outBuf[384];
  snprintf(
    outBuf,
    sizeof(outBuf),
    "{\"esp32_ok\":true,\"top_class\":\"%s\",\"tumor_stage\":\"%s\",\"orads_category\":\"%s\",\"staging_score\":%.1f,\"alert_level\":%d,\"esp32_compute_us\":%lu,\"free_heap_bytes\":%lu}",
    topClass,
    stageCode,
    oradsCategory,
    roundedScore,
    alertLevel,
    elapsedUs,
    (unsigned long)ESP.getFreeHeap()
  );
  Serial.println(outBuf);
}

void setup() {
  pinMode(STATUS_LED_PIN, OUTPUT);
  digitalWrite(STATUS_LED_PIN, LOW);
  Serial.begin(SERIAL_BAUD);
  serialBuffer.reserve(512);
}

void loop() {
  updateOnboardLed();

  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n') {
      serialBuffer.trim();
      if (serialBuffer.length() > 0) {
        handleJsonLine(serialBuffer);
      }
      serialBuffer = "";
    } else if (c != '\r') {
      if (serialBuffer.length() < 510) {
        serialBuffer += c;
      }
    }
  }
}
