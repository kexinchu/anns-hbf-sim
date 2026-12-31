"""Run the unmodified EPFL 3D-ICE binary on a solid column with insulated sides."""

import math
from pathlib import Path
import subprocess


def ice_column(executable, out, layers, step_us):
    out.mkdir(parents=True, exist_ok=True)
    height_um = 800 / layers
    ambient_k = 300
    # Top boundary half-cell and film resistances in series give G_sink = G_inter.
    # A zero-HTC bottom sink imposes zero flux at its face.
    top_htc = 2 * 1.30e-4 / height_um  # W/(um^2 K)
    stack = f"""material silicon :
 thermal conductivity 1.30e-4 ;
 volumetric heat capacity 1.628e-12 ;
top heat sink :
 heat transfer coefficient {top_htc:.12e} ;
 temperature {ambient_k} ;
bottom heat sink :
 heat transfer coefficient 0.0 ;
 temperature {ambient_k} ;
dimensions :
 chip length 10000, width 10000 ;
 cell length 10000, width 10000 ;
die active :
 source {height_um} silicon ;
stack:
"""
    stack += ''.join(f' die d{i} active floorplan "zero.flp" ;\n' for i in range(layers))
    stack += f'solver:\n transient step {step_us * 1e-6:.12e}, slot 1e-3 ;\n initial temperature 320 ;\noutput:\n'
    stack += ''.join(f' T ( d{i}, 0, 0, "z{i}.txt", slot ) ;\n' for i in range(layers))
    (out / 'column.stk').write_text(stack)
    (out / 'zero.flp').write_text('diearea:\n position 0, 0 ;\n dimension 10000, 10000 ;\n power values ' +
                                  ', '.join(['0.0'] * 10) + ' ;\n')
    with (out / 'emulator.log').open('w') as log:
        subprocess.run([executable, 'column.stk'], cwd=out, stdout=log, stderr=log, check=True)
    by_layer = []
    for i in range(layers):
        readings = [tuple(map(float, line.split())) for line in (out / f'z{i}.txt').read_text().splitlines()
                    if line.strip() and not line.startswith('%')]
        if len(readings) != 10:
            raise ValueError(f'missing 3D-ICE readings {i=} {len(readings)=}')
        if any(not math.isclose(t, (j+1)*1e-3, rel_tol=1e-8) for j, (t, _) in enumerate(readings)):
            raise ValueError('3D-ICE output time does not match its requested slots')
        by_layer.append([t - ambient_k for _, t in readings])
    return list(zip(*by_layer))
