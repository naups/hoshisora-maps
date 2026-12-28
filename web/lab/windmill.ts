export const bearing = 'create:windmill_bearing';
export const white = 'create:white_sail';
export const red = 'create:red_sail';
export const windmillState = 'facing=south';
export const windmillParts = [bearing, white, red];

// Placement relative to the bearing, in blocks and radians about the Z axis.
export const placements = [{ id: bearing, x: 0, y: 0, rotationZ: 0 }];
for (let arm = 0; arm < 4; arm++) {
  const rotationZ = arm * Math.PI / 2 + .28;
  const cos = Math.cos(rotationZ), sin = Math.sin(rotationZ);
  for (let i = 1; i <= 4; i++) for (let j = 0; j < 2; j++) {
    placements.push({
      id: i === 4 || (j === 1 && i === 1) ? red : white,
      x: j * cos - i * sin, y: j * sin + i * cos, rotationZ,
    });
  }
}
