import React from 'react';
import { StatusBar, StyleSheet, View } from 'react-native';
import { AuditCameraScreen } from './src/components/AuditCameraScreen';

function App() {
  return (
    <View style={styles.container}>
      <StatusBar barStyle="light-content" backgroundColor="#090d16" />
      <AuditCameraScreen />
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#090d16',
  },
});

export default App;
