import React from 'react';
import {Composition} from 'remotion';
import {AncSignalFlow} from './AncSignalFlow';

export const Root: React.FC = () => {
  return (
    <Composition
      id="anc-signal-flow"
      component={AncSignalFlow}
      durationInFrames={360}
      fps={30}
      width={1920}
      height={1080}
    />
  );
};
