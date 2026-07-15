import openpyxl
from pathlib import Path

req = ['Variables Used', 'Profitability Equation', 'Prediction Logic',
       'Variable Selection Logic', 'Coefficient/Weight Derivation',
       'Feature Transformations', 'Business Logic', 'Assumptions',
       'Validation Approach']

lines = []
for f in ['S1_rewards_tilt.xlsx', 'S2_lend_tilt.xlsx', 'S3_diversity_consensus.xlsx']:
    p = Path('outputs/optimized') / f
    wb = openpyxl.load_workbook(p)
    ws = wb['Predictions']
    n = ws.max_row - 1
    filled = sum(1 for r in range(2, ws.max_row + 1) if ws.cell(r, 2).value is not None)
    wsf = wb['Profitability Framework']
    secs = {wsf.cell(r, 1).value: (wsf.cell(r, 2).value or '') for r in range(2, wsf.max_row + 1)}
    blank = [s for s in req if not str(secs.get(s, '')).strip()]
    lines.append(f'{f}: rows={n} filled={filled} blank_sections={blank}')

Path('outputs/optimized/_sval.txt').write_text('\n'.join(lines) + '\n')
