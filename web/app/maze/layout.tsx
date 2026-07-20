import type { Metadata } from 'next';

export const metadata: Metadata = {
  title: 'MazeDiT — masked-diffusion maze solver',
  description:
    'A 1.38M-parameter Diffusion Transformer solving 30x30 mazes as masked discrete diffusion, running entirely in your browser via ONNX.',
};

export default function MazeLayout({ children }: { children: React.ReactNode }) {
  return children;
}
