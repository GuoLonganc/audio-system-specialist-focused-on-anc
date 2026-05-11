import React from 'react';
import {
  AbsoluteFill,
  interpolate,
  spring,
  useCurrentFrame,
  useVideoConfig,
} from 'remotion';

const W = 1920;
const H = 1080;

type Point = {x: number; y: number};

const clamp = (value: number, min: number, max: number) =>
  Math.min(max, Math.max(min, value));

const engineSample = (t: number) => {
  const rpmMod = 1 + 0.06 * Math.sin(2 * Math.PI * 0.23 * t);
  const f0 = 54 * rpmMod;
  return (
    0.7 * Math.sin(2 * Math.PI * f0 * t) +
    0.32 * Math.sin(2 * Math.PI * 2 * f0 * t + 0.7) +
    0.18 * Math.sin(2 * Math.PI * 3 * f0 * t + 1.2) +
    0.08 * Math.sin(2 * Math.PI * 17 * t)
  );
};

const antiNoiseSample = (t: number) => -0.82 * engineSample(Math.max(0, t - 0.018));

const residualSample = (t: number, mix: number) =>
  engineSample(t) + mix * antiNoiseSample(t);

const wavePath = (
  x: number,
  y: number,
  width: number,
  height: number,
  frame: number,
  fn: (t: number) => number,
  gain = 1
) => {
  const samples = 112;
  const points: string[] = [];
  for (let i = 0; i < samples; i++) {
    const u = i / (samples - 1);
    const t = frame / 30 + u * 0.115;
    const amp = clamp(fn(t) * gain, -1, 1);
    points.push(`${x + u * width},${y + height / 2 - amp * height * 0.38}`);
  }
  return `M ${points.join(' L ')}`;
};

const movingDash = (frame: number, offset = 0) => {
  const p = (frame * 10 + offset) % 120;
  return `${p} 36 16 36`;
};

const Arrow: React.FC<{
  from: Point;
  to: Point;
  color: string;
  frame: number;
  label?: string;
  dashed?: boolean;
  offset?: number;
}> = ({from, to, color, frame, label, dashed, offset = 0}) => {
  const mid = {x: (from.x + to.x) / 2, y: (from.y + to.y) / 2};
  return (
    <g>
      <line
        x1={from.x}
        y1={from.y}
        x2={to.x}
        y2={to.y}
        stroke={color}
        strokeWidth={5}
        strokeLinecap="round"
        strokeDasharray={dashed ? '18 18' : movingDash(frame, offset)}
        opacity={0.95}
        markerEnd={`url(#arrow-${color.replace('#', '')})`}
      />
      {label ? (
        <text x={mid.x} y={mid.y - 18} fill={color} fontSize={24} textAnchor="middle">
          {label}
        </text>
      ) : null}
    </g>
  );
};

const Block: React.FC<{
  x: number;
  y: number;
  width: number;
  height: number;
  title: string;
  subtitle: string;
  color: string;
  active?: boolean;
}> = ({x, y, width, height, title, subtitle, color, active}) => (
  <g>
    <rect
      x={x}
      y={y}
      width={width}
      height={height}
      rx={8}
      fill="#111827"
      stroke={color}
      strokeWidth={active ? 5 : 3}
      opacity={0.96}
    />
    <text x={x + 28} y={y + 48} fill="#f8fafc" fontSize={31} fontWeight={700}>
      {title}
    </text>
    <text x={x + 28} y={y + 88} fill="#cbd5e1" fontSize={22}>
      {subtitle}
    </text>
  </g>
);

const WavePanel: React.FC<{
  x: number;
  y: number;
  title: string;
  color: string;
  frame: number;
  fn: (t: number) => number;
  gain?: number;
}> = ({x, y, title, color, frame, fn, gain = 1}) => (
  <g>
    <rect x={x} y={y} width={360} height={132} rx={8} fill="#0b1220" stroke="#334155" strokeWidth={2} />
    <text x={x + 22} y={y + 34} fill="#dbeafe" fontSize={22} fontWeight={700}>
      {title}
    </text>
    <line x1={x + 22} y1={y + 78} x2={x + 338} y2={y + 78} stroke="#334155" strokeWidth={2} />
    <path d={wavePath(x + 22, y + 34, 316, 88, frame, fn, gain)} fill="none" stroke={color} strokeWidth={4} />
  </g>
);

const WaveFronts: React.FC<{frame: number; active: number}> = ({frame, active}) => {
  const engine = Array.from({length: 5}, (_, index) => {
    const phase = ((frame * 2.2 + index * 38) % 190) / 190;
    const rx = 72 + phase * 430;
    const ry = 34 + phase * 160;
    return (
      <ellipse
        key={`engine-${index}`}
        cx={1122}
        cy={528}
        rx={rx}
        ry={ry}
        fill="none"
        stroke="#fb923c"
        strokeWidth={5 - phase * 2.5}
        opacity={(1 - phase) * (0.85 - active * 0.25)}
      />
    );
  });

  const anti = Array.from({length: 5}, (_, index) => {
    const phase = ((frame * 2.2 + index * 38 + 82) % 190) / 190;
    const rx = 36 + phase * 360;
    const ry = 24 + phase * 145;
    return (
      <ellipse
        key={`anti-${index}`}
        cx={1282}
        cy={388}
        rx={rx * 0.78}
        ry={ry * 1.15}
        fill="none"
        stroke="#22d3ee"
        strokeWidth={5 - phase * 2.2}
        opacity={active * (1 - phase) * 0.9}
        strokeDasharray="18 14"
      />
    );
  });

  return (
    <g clipPath="url(#carClip)">
      {engine}
      {anti}
      <path
        d="M1115 528 C1205 500 1278 466 1368 448"
        fill="none"
        stroke="#fb923c"
        strokeWidth={8}
        strokeLinecap="round"
        opacity={0.75 - active * 0.25}
        markerEnd="url(#arrow-f97316)"
      />
      <path
        d="M1282 388 C1304 408 1336 430 1368 448"
        fill="none"
        stroke="#22d3ee"
        strokeWidth={8}
        strokeLinecap="round"
        opacity={active * 0.95}
        strokeDasharray="14 12"
        markerEnd="url(#arrow-22d3ee)"
      />
    </g>
  );
};

const CarPressureMap: React.FC<{frame: number; active: number}> = ({frame, active}) => {
  const cells = [];
  const cols = 22;
  const rows = 13;
  const cabinPath =
    'M1184 422 L1244 360 L1568 360 L1640 420 L1640 660 L1578 708 L1248 708 L1184 658 Z';
  const sectionPath =
    'M1118 528 L1184 422 L1244 360 L1568 360 L1640 420 L1694 528 L1640 660 L1578 708 L1248 708 L1184 658 Z';

  for (let j = 0; j < rows; j++) {
    for (let i = 0; i < cols; i++) {
      const nx = i / (cols - 1);
      const ny = j / (rows - 1);
      const engineWave = Math.sin(frame * 0.11 - nx * Math.PI * 5.4 + ny * 1.2);
      const engineEnvelope = 1.02 - 0.48 * nx + 0.18 * Math.cos((ny - 0.5) * Math.PI * 2);
      const primary = clamp(0.56 + engineEnvelope * 0.32 + engineWave * 0.16, 0.42, 1);
      const antiWave = Math.sin(frame * 0.11 - nx * Math.PI * 5.4 + ny * 1.2 + Math.PI);
      const localCancel = 0.18 + 0.1 * antiWave + 0.06 * nx + 0.05 * Math.abs(ny - 0.48);
      const residual = clamp(localCancel, 0.06, 0.34);
      const convergence = active * active;
      const value = clamp(primary * (1 - convergence) + residual * convergence, 0, 1);
      const hue = interpolate(value, [0, 0.5, 1], [215, 65, 8]);
      const light = interpolate(value, [0, 1], [42, 55]);
      cells.push(
        <rect
          key={`${i}-${j}`}
          x={1200 + i * 20}
          y={386 + j * 23}
          width={22}
          height={25}
          fill={`hsl(${hue}, 88%, ${light}%)`}
          opacity={0.9}
        />
      );
    }
  }

  return (
    <g>
      <text x={1128} y={290} fill="#f8fafc" fontSize={34} fontWeight={800}>
        generic sedan cabin acoustic cavity
      </text>
      <text x={1128} y={324} fill="#cbd5e1" fontSize={20}>
        CAE-style section: firewall source to door speaker to driver-ear mic
      </text>
      <clipPath id="carClip">
        <path d={cabinPath} />
      </clipPath>
      <path d={sectionPath} fill="#101b2d" stroke="#e2e8f0" strokeWidth={5} />
      <path
        d="M1118 528 L1184 422 L1184 658 Z"
        fill="#7c2d12"
        stroke="#fb923c"
        strokeWidth={4}
      />
      <text x={1160} y={526} fill="#fed7aa" fontSize={20} textAnchor="middle" fontWeight={800} transform="rotate(-90 1160 526)">
        firewall
      </text>
      <path
        d="M1640 420 L1694 528 L1640 660 Z"
        fill="#0b1220"
        stroke="#64748b"
        strokeWidth={3}
      />
      <line x1={1244} y1={360} x2={1248} y2={708} stroke="#94a3b8" strokeWidth={3} />
      <line x1={1568} y1={360} x2={1578} y2={708} stroke="#94a3b8" strokeWidth={3} />
      <line x1={1184} y1={528} x2={1640} y2={528} stroke="#64748b" strokeWidth={2} opacity={0.8} />
      {Array.from({length: 7}, (_, i) => (
        <line
          key={`vgrid-${i}`}
          x1={1248 + i * 52}
          y1={370}
          x2={1248 + i * 52}
          y2={698}
          stroke="#334155"
          strokeWidth={1.5}
          opacity={0.65}
        />
      ))}
      {Array.from({length: 5}, (_, i) => (
        <line
          key={`hgrid-${i}`}
          x1={1200}
          y1={410 + i * 62}
          x2={1624}
          y2={410 + i * 62}
          stroke="#334155"
          strokeWidth={1.5}
          opacity={0.65}
        />
      ))}
      <g clipPath="url(#carClip)">{cells}</g>
      <WaveFronts frame={frame} active={active} />
      <path d={cabinPath} fill="none" stroke="#e2e8f0" strokeWidth={4} />
      <rect x={1302} y={418} width={106} height={88} rx={6} fill="#0f172a" stroke="#94a3b8" strokeWidth={3} />
      <rect x={1462} y={418} width={106} height={88} rx={6} fill="#0f172a" stroke="#94a3b8" strokeWidth={3} />
      <rect x={1302} y={558} width={106} height={88} rx={6} fill="#0f172a" stroke="#94a3b8" strokeWidth={3} />
      <rect x={1462} y={558} width={106} height={88} rx={6} fill="#0f172a" stroke="#94a3b8" strokeWidth={3} />
      <text x={1346} y={650} fill="#94a3b8" fontSize={18} textAnchor="middle">
        seat impedance
      </text>
      <rect x={1226} y={382} width={420} height={26} rx={4} fill="#1e293b" stroke="#94a3b8" strokeWidth={2} />
      <rect x={1224} y={660} width={420} height={26} rx={4} fill="#1e293b" stroke="#94a3b8" strokeWidth={2} />
      <text x={1434} y={402} fill="#cbd5e1" fontSize={16} textAnchor="middle">
        door boundary
      </text>
      <circle cx={1270} cy={454} r={22} fill="none" stroke="#e2e8f0" strokeWidth={4} />
      <text x={1356} y={484} fill="#f8fafc" fontSize={20} textAnchor="middle" fontWeight={800}>
        driver
      </text>
      <circle cx={1282} cy={388} r={24} fill="#22d3ee" stroke="#ecfeff" strokeWidth={4} />
      <text x={1282} y={396} fill="#082f49" fontSize={22} textAnchor="middle" fontWeight={800}>
        SPK
      </text>
      <text x={1358} y={350} fill="#67e8f9" fontSize={17} textAnchor="middle" fontWeight={800}>
        door speaker
      </text>
      <circle cx={1368} cy={448} r={18} fill="#f8fafc" stroke="#fef3c7" strokeWidth={4} />
      <text x={1424} y={402} fill="#f8fafc" fontSize={20} textAnchor="middle" fontWeight={800}>
        ear mic
      </text>
      <text x={1368} y={476} fill="#f8fafc" fontSize={22} textAnchor="middle">
        e(n)
      </text>
      <text x={1598} y={392} fill={active > 0.5 ? '#67e8f9' : '#fca5a5'} fontSize={24} fontWeight={800}>
        {active > 0.5 ? 'ANC ON: anti-phase wave' : 'ANC OFF: engine wave'}
      </text>
      <rect x={1130} y={352} width={90} height={22} rx={4} fill="#f97316" opacity={0.9} />
      <text x={1175} y={347} fill="#fed7aa" fontSize={17} textAnchor="middle">
        firewall source
      </text>
      <text x={1168} y={646} fill="#fed7aa" fontSize={22} fontWeight={800}>
        engine noise enters cabin
      </text>
      <text x={1300} y={684} fill="#67e8f9" fontSize={22} fontWeight={800} opacity={active}>
        anti-phase wave to driver ear
      </text>
      <rect x={1128} y={712} width={490} height={20} rx={10} fill="#334155" />
      <rect
        x={1128}
        y={712}
        width={490 * (1 - active * 0.78)}
        height={20}
        rx={10}
        fill={active > 0.55 ? '#22c55e' : '#f97316'}
      />
      <text x={1128} y={700} fill="#f8fafc" fontSize={22} fontWeight={700}>
        residual pressure at e(n): {(100 - active * 78).toFixed(0)}%
      </text>
      <text x={1128} y={750} fill="#93c5fd" fontSize={25} fontWeight={700}>
        蓝/绿: 低残余声压
      </text>
      <text x={1420} y={750} fill="#fca5a5" fontSize={25} fontWeight={700}>
        黄/红: 发动机噪声强
      </text>
      <text x={1128} y={786} fill="#94a3b8" fontSize={17}>
        parameterized cavity, not a measured mesh
      </text>
    </g>
  );
};

export const AncSignalFlow: React.FC = () => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();
  const t = frame / fps;
  const intro = spring({frame, fps, config: {damping: 22, stiffness: 80}});
  const adapt = interpolate(frame, [50, 240], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});
  const residualGain = interpolate(adapt, [0, 1], [1, 0.28]);
  const pressureActive = interpolate(frame, [50, 240], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });

  return (
    <AbsoluteFill style={{background: '#07111f', fontFamily: 'Inter, Arial, sans-serif'}}>
      <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`}>
        <defs>
          {['38bdf8', 'f97316', '22c55e', '22d3ee', 'eab308', 'f43f5e'].map((c) => (
            <marker key={c} id={`arrow-${c}`} markerWidth="14" markerHeight="14" refX="10" refY="5" orient="auto">
              <path d="M0,0 L10,5 L0,10 z" fill={`#${c}`} />
            </marker>
          ))}
          <radialGradient id="glow" cx="50%" cy="50%" r="60%">
            <stop offset="0%" stopColor="#1e40af" stopOpacity="0.55" />
            <stop offset="100%" stopColor="#07111f" stopOpacity="0" />
          </radialGradient>
        </defs>

        <rect x={0} y={0} width={W} height={H} fill="#07111f" />
        <circle cx={960} cy={540} r={760} fill="url(#glow)" opacity={0.55} />

        <g opacity={intro}>
          <text x={92} y={92} fill="#f8fafc" fontSize={42} fontWeight={850}>
            单通道车内 ANC signal flow: engine noise → speaker anti-noise
          </text>
          <text x={94} y={132} fill="#cbd5e1" fontSize={25}>
            模拟发动机低频谐波噪声；参考电信号驱动自适应滤波器；扬声器声场与原始声场相消。
          </text>

          <WavePanel x={92} y={192} title="发动机噪声 d(n)" color="#f97316" frame={frame} fn={engineSample} gain={0.78} />
          <WavePanel
            x={92}
            y={352}
            title="参考电信号 x(n)"
            color="#38bdf8"
            frame={frame}
            fn={(tt) => 0.72 * engineSample(tt + 0.012)}
            gain={0.72}
          />
          <WavePanel
            x={92}
            y={512}
            title="扬声器信号 y(n)"
            color="#22c55e"
            frame={frame}
            fn={antiNoiseSample}
            gain={adapt}
          />
          <WavePanel
            x={92}
            y={672}
            title="残余误差信号 e(n)"
            color="#eab308"
            frame={frame}
            fn={(tt) => residualSample(tt, adapt)}
            gain={residualGain}
          />

          <Block
            x={570}
            y={256}
            width={360}
            height={126}
            title="参考传感器"
            subtitle="tach / reference mic pickup"
            color="#38bdf8"
            active={frame % 60 < 30}
          />
          <Block
            x={570}
            y={454}
            width={360}
            height={138}
            title="自适应 ANC 控制器"
            subtitle="W(z), FxLMS / nFxLMS update"
            color="#22c55e"
            active={adapt > 0.45}
          />
          <Block
            x={570}
            y={656}
            width={360}
            height={128}
            title="功放 + 车载扬声器"
            subtitle="secondary source: y(n)"
            color="#22c55e"
            active={adapt > 0.65}
          />

          <Arrow from={{x: 452, y: 418}} to={{x: 570, y: 318}} color="#38bdf8" frame={frame} label="x(n)" />
          <Arrow from={{x: 750, y: 382}} to={{x: 750, y: 454}} color="#38bdf8" frame={frame} />
          <Arrow from={{x: 750, y: 592}} to={{x: 750, y: 656}} color="#22c55e" frame={frame} label="y(n)" />
          <Arrow from={{x: 930, y: 720}} to={{x: 1282, y: 388}} color="#22c55e" frame={frame} label="door speaker y(n)" offset={50} />
          <Arrow from={{x: 452, y: 258}} to={{x: 1124, y: 454}} color="#f97316" frame={frame} offset={30} />
          <text x={986} y={406} fill="#f97316" fontSize={24} textAnchor="middle">
            primary acoustic path P(z)
          </text>
          <Arrow from={{x: 1368, y: 448}} to={{x: 930, y: 523}} color="#eab308" frame={frame} label="ear mic feedback e(n)" dashed />

          <CarPressureMap frame={frame} active={pressureActive} />

          <g transform={`translate(1080 828) scale(${0.95 + 0.05 * Math.sin(t * Math.PI * 2)})`}>
            <rect x={0} y={0} width={670} height={112} rx={8} fill="#0f172a" stroke="#475569" strokeWidth={3} />
            <text x={30} y={43} fill="#f8fafc" fontSize={28} fontWeight={800}>
              叠加关系
            </text>
            <text x={30} y={82} fill="#cbd5e1" fontSize={24}>
              error mic: e(n) = d(n) + S(z)y(n)，目标是在乘员耳位降低低频残余声压。
            </text>
          </g>

          <g transform="translate(570 858)">
            <rect x={0} y={0} width={360} height={78} rx={8} fill="#111827" stroke="#334155" strokeWidth={2} />
            <text x={26} y={32} fill="#cbd5e1" fontSize={21}>
              当前抑制量示意
            </text>
            <rect x={26} y={48} width={300} height={12} rx={6} fill="#334155" />
            <rect x={26} y={48} width={300 * adapt} height={12} rx={6} fill="#22c55e" />
          </g>
        </g>
      </svg>
    </AbsoluteFill>
  );
};
