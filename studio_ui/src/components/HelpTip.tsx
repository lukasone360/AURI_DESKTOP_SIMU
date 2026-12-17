import React, { useState } from 'react';

interface Props {
  text: string;
}

export const HelpTip: React.FC<Props> = ({ text }) => {
  const [pos, setPos] = useState<{ x: number; y: number } | null>(null);

  return (
    <span
      className="help-tip"
      onMouseEnter={(e) => {
        const rect = e.currentTarget.getBoundingClientRect();
        const x = Math.min(Math.max(rect.left - 235, 12), window.innerWidth - 245);
        const y = Math.min(Math.max(rect.top - 10, 12), window.innerHeight - 90);
        setPos({ x, y });
      }}
      onMouseLeave={() => setPos(null)}
    >
      ?
      {pos && (
        <span
          className="help-tip-box"
          style={{ display: 'block', left: pos.x, top: pos.y }}
        >
          {text}
        </span>
      )}
    </span>
  );
};
