"""Read pooled sieve data from the approved source workbook without publishing sample IDs."""
import csv
from input_loader import WORK,load_book
s=load_book()['Particle size']
rows=list(s.values)[10:16]
assert len(rows)==6
with (WORK/'particle_size_summary.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['Sieve (mm)','0–40 cm (%)','1–4 m (%)']);w.writerows([r[:3] for r in rows])
print('Column totals: ',[sum(float(r[i]) for r in rows) for i in [1,2]])
print('Retained fractions:',[sum(float(r[i]) for r in rows[:-1]) for i in [1,2]])
