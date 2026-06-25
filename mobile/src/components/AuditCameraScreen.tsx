import React, { useState, useEffect, useRef } from 'react';
import { StyleSheet, Text, View, TouchableOpacity, SafeAreaView, ActivityIndicator } from 'react-native';
import { Camera, useCameraDevice, useCameraPermission } from 'react-native-vision-camera';
import { gyroscope, SensorTypes, setUpdateIntervalForType } from 'react-native-sensors';
import { subscription } from 'rxjs'; // For typing subscription
import { ValidationPipelineEngine } from '../services/ValidationPipelineEngine';

// Set Gyroscope sample rate to 60Hz (approx 16.6ms interval)
setUpdateIntervalForType(SensorTypes.gyroscope, 16);

export const AuditCameraScreen: React.FC = () => {
  const { hasPermission, requestPermission } = useCameraPermission();
  const device = useCameraDevice('back');
  const cameraRef = useRef<Camera>(null);

  // HUD Warning & Interaction States
  const [isTooShaky, setIsTooShaky] = useState(false);
  const [isLowLight, setIsLowLight] = useState(false);
  const [isValidating, setIsValidating] = useState(false);
  const [feedbackMessage, setFeedbackMessage] = useState<string | null>(null);
  const [telemetry, setTelemetry] = useState<any>(null);

  useEffect(() => {
    // Request camera permissions on mount
    if (!hasPermission) {
      requestPermission();
    }

    // Subscribe to Gyroscope sensor at 60Hz
    const gyroSubscription = gyroscope.subscribe(
      ({ x, y, z }) => {
        // Calculate Gyroscope vector delta magnitude
        const magnitude = Math.abs(x) + Math.abs(y) + Math.abs(z);
        if (magnitude > 2.5) {
          setIsTooShaky(true);
        } else {
          setIsTooShaky(false);
        }
      },
      (error) => {
        console.error('Gyroscope sensor not available:', error);
      }
    );

    return () => {
      gyroSubscription.unsubscribe();
    };
  }, [hasPermission]);

  // Shutter button capture action
  const handleCapture = async () => {
    // Shutter button is locked if HUD warnings are active
    if (isTooShaky || isLowLight || !cameraRef.current || isValidating) {
      return;
    }

    setIsValidating(true);
    setFeedbackMessage(null);
    setTelemetry(null);

    try {
      // Capture frame file
      const photo = await cameraRef.current.takePhoto({
        flash: isLowLight ? 'on' : 'off',
        enableShutterSound: true,
      });

      console.log('Frame captured:', photo.path);

      // Execute local high-speed validation pipeline
      const pipelineResult = await ValidationPipelineEngine.runPipeline(photo.path);

      setTelemetry(pipelineResult.telemetry);

      if (pipelineResult.status === 'PASS') {
        setFeedbackMessage('✅ VERIFICATION APPROVED! Uploading proof...');
        // Execute server upload step
        await ValidationPipelineEngine.uploadProof(photo.path);
      } else {
        // Render custom SLM natural instructions
        setFeedbackMessage(`❌ Fail: ${pipelineResult.instruction}`);
      }
    } catch (error: any) {
      console.error('Capture pipeline failed:', error);
      setFeedbackMessage(`Error: ${error.message || 'System validation failed'}`);
    } finally {
      setIsValidating(false);
    }
  };

  // Monitor Vision Camera Frame Exposure Metadata Callback (Native or simulation check)
  const handleInitialized = () => {
    console.log('Vision Camera preview initialized');
    // Simulated real-time exposure coefficient logic (e.g. format checking or native metadata hook)
  };

  // Lock shutter button when any Step 0 warning is active
  const isShutterLocked = isTooShaky || isLowLight || isValidating;

  if (!hasPermission) {
    return (
      <View style={styles.centered}>
        <Text style={styles.errorText}>Camera Permission Required</Text>
      </View>
    );
  }

  if (!device) {
    return (
      <View style={styles.centered}>
        <Text style={styles.errorText}>No Back Camera Found</Text>
      </View>
    );
  }

  return (
    <SafeAreaView style={styles.container}>
      <View style={styles.cameraWrapper}>
        <Camera
          ref={cameraRef}
          style={StyleSheet.absoluteFill}
          device={device}
          isActive={!isValidating}
          photo={true}
          onInitialized={handleInitialized}
        />

        {/* Real-time Hardware HUD Overlays (Step 0) */}
        <View style={styles.hudOverlay}>
          {isTooShaky && (
            <View style={[styles.hudAlert, styles.dangerAlert]}>
              <Text style={styles.hudText}>🛑 HOLD CAMERA STEADY</Text>
            </View>
          )}

          {isLowLight && (
            <View style={[styles.hudAlert, styles.warningAlert]}>
              <Text style={styles.hudText}>⚠️ LOW LIGHT DETECTED</Text>
            </View>
          )}
        </View>

        {/* Framing Grid HUD Guide */}
        <View style={styles.gridOverlay}>
          <View style={styles.gridRow} />
          <View style={styles.gridRow} />
          <View style={styles.gridCol} />
          <View style={styles.gridCol} />
        </View>
      </View>

      {/* Control Panel Footer */}
      <View style={styles.controlPanel}>
        {isValidating && (
          <ActivityIndicator size="small" color="#4f46e5" style={styles.loader} />
        )}

        {/* Pipeline Instruction HUD */}
        {feedbackMessage && (
          <View style={styles.instructionContainer}>
            <Text style={styles.instructionText}>{feedbackMessage}</Text>
          </View>
        )}

        {/* Shutter Button Module */}
        <TouchableOpacity
          style={[
            styles.shutterButton,
            isShutterLocked && styles.shutterLocked,
          ]}
          onPress={handleCapture}
          disabled={isShutterLocked}
        >
          <View style={styles.shutterInner} />
        </TouchableOpacity>

        {/* Real-Time Telemetry Stats Panel */}
        {telemetry && (
          <View style={styles.telemetryContainer}>
            <Text style={styles.telemetryHeader}>Core Telemetry Metrics</Text>
            <View style={styles.telemetryRow}>
              <Text style={styles.telemetryLabel}>Sharpness Index:</Text>
              <Text style={styles.telemetryValue}>{Math.round(telemetry.sharpness_score)}</Text>
            </View>
            <View style={styles.telemetryRow}>
              <Text style={styles.telemetryLabel}>Brightness Level:</Text>
              <Text style={styles.telemetryValue}>{Math.round(telemetry.brightness_score)}</Text>
            </View>
            <View style={styles.telemetryRow}>
              <Text style={styles.telemetryLabel}>Execution Duration:</Text>
              <Text style={styles.telemetryValue}>{telemetry.latency.total_ms.toFixed(1)} ms</Text>
            </View>
          </View>
        )}
      </View>
    </SafeAreaView>
  );
};

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#090d16',
  },
  centered: {
    flex: 1,
    justifyContent: 'center',
    align-items: 'center',
    backgroundColor: '#090d16',
  },
  cameraWrapper: {
    flex: 1.5,
    overflow: 'hidden',
    position: 'relative',
  },
  hudOverlay: {
    position: 'absolute',
    top: 20,
    left: 20,
    right: 20,
    zIndex: 10,
    alignItems: 'center',
  },
  hudAlert: {
    paddingVertical: 10,
    paddingHorizontal: 20,
    borderRadius: 8,
    marginVertical: 4,
    width: '100%',
    alignItems: 'center',
  },
  dangerAlert: {
    backgroundColor: 'rgba(239, 68, 68, 0.95)',
  },
  warningAlert: {
    backgroundColor: 'rgba(245, 158, 11, 0.95)',
  },
  hudText: {
    color: '#ffffff',
    fontWeight: 'bold',
    fontSize: 14,
    letterSpacing: 0.5,
  },
  gridOverlay: {
    ...StyleSheet.absoluteFillObject,
    pointerEvents: 'none',
  },
  gridRow: {
    position: 'absolute',
    left: 0,
    right: 0,
    height: 1,
    backgroundColor: 'rgba(255, 255, 255, 0.15)',
    top: '33.3%',
  },
  gridCol: {
    position: 'absolute',
    top: 0,
    bottom: 0,
    width: 1,
    backgroundColor: 'rgba(255, 255, 255, 0.15)',
    left: '33.3%',
  },
  controlPanel: {
    flex: 1,
    padding: 24,
    alignItems: 'center',
    justifyContent: 'space-around',
    borderTopWidth: 1,
    borderTopColor: 'rgba(255, 255, 255, 0.08)',
  },
  loader: {
    marginBottom: 8,
  },
  instructionContainer: {
    width: '100%',
    padding: 12,
    backgroundColor: 'rgba(255, 255, 255, 0.03)',
    borderRadius: 10,
    borderWidth: 1,
    borderColor: 'rgba(255, 255, 255, 0.08)',
    marginBottom: 12,
  },
  instructionText: {
    color: '#f3f4f6',
    textAlign: 'center',
    fontSize: 14,
    fontWeight: '500',
    lineHeight: 20,
  },
  shutterButton: {
    width: 72,
    height: 72,
    borderRadius: 36,
    borderWidth: 4,
    borderColor: '#ffffff',
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: 'transparent',
  },
  shutterInner: {
    width: 56,
    height: 56,
    borderRadius: 28,
    backgroundColor: '#ffffff',
  },
  shutterLocked: {
    borderColor: 'rgba(255, 255, 255, 0.3)',
    backgroundColor: 'rgba(255, 255, 255, 0.05)',
  },
  telemetryContainer: {
    width: '100%',
    marginTop: 12,
    padding: 12,
    borderRadius: 10,
    backgroundColor: 'rgba(0, 0, 0, 0.2)',
  },
  telemetryHeader: {
    fontSize: 12,
    fontWeight: 'bold',
    color: '#818cf8',
    textTransform: 'uppercase',
    marginBottom: 8,
    letterSpacing: 0.5,
  },
  telemetryRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginVertical: 2,
  },
  telemetryLabel: {
    color: '#9ca3af',
    fontSize: 12,
  },
  telemetryValue: {
    color: '#f3f4f6',
    fontWeight: '600',
    fontSize: 12,
  },
  errorText: {
    color: '#ef4444',
    fontWeight: 'bold',
    fontSize: 16,
  },
});
