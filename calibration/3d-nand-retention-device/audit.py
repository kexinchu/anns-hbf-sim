"""Read measured plot coordinates from the authors' vector PDF and audit the published model."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import fmean, linear_regression
import subprocess
import tempfile
from xml.etree import ElementTree

SOURCE = ('https://people.inf.ethz.ch/omutlu/pub/'
          '3D-NAND-flash-lifetime-early-retention-loss-and-process-variation_sigmetrics18_pomacs18-twocolumn.pdf')
SHA = 'f92b4801995cc7042f8fa015d68592656ca879734ab6fcd1eb80e0d0ef98e9d6'
HEATWATCH = 'https://users.ece.cmu.edu/~saugatag/papers/18hpca_heatwatch.pdf'
HEAT_SHA = 'a1d2140c3c9c0ae2fedf7741f1e9d2af2fe777742509fc19875a5c559cc2f608'
# Exact fixture: these transforms identify the embedded Matplotlib panels.
PLOTS = {7: '252.646)', 22: '560.853)', 25: '597.388)'}
COLORS = {'rgb(12.205505%, 46.702576%, 70.506287%)': 'MSB',
          'rgb(100%, 49.804688%, 5.499268%)': 'LSB'}
NUMBER = r'-?\d+(?:\.\d+)?'
BLACK = 'rgb(0%, 0%, 0%)'
TABLE2 = {'MSB': (5.49e-6, .16, 1.33e-4, -13.11), 'LSB': (7.92e-6, .25, 3.28e-5, -12.72)}


def graph(pdf, work, page, transform):
    svg = work / f'p{page}.svg'
    subprocess.run(['pdftocairo','-f',str(page),'-l',str(page),'-svg',pdf,svg], check=True)
    return [p for p in ElementTree.parse(svg).findall('.//{*}path')
            if p.get('transform', '').endswith(transform)]


def lines(path):
    return [(float(x), float(y)) for x,y in re.findall(f'[ML] ({NUMBER}) ({NUMBER})', path.get('d',''))]


class Axes:
    """Recover bounds from the bottom panel's major tick strokes, independent of marker values."""
    def __init__(self, paths, first_x, last_x, first_y, last_y, nx, ny):
        horizontal, vertical = [], []
        for path in paths:
            seg = lines(path)
            if path.get('stroke') != BLACK or len(seg) != 2:
                continue
            (x,y),(a,b) = seg
            if a == x and abs(y-b-35) < .2:
                vertical.append((x,y))
            if b == y and abs(x-a-35) < .2:
                horizontal.append((x,y))
        bottom = min(y for x,y in vertical)
        xticks = sorted(x for x,y in vertical if abs(y-bottom) < 0.2)
        yticks = sorted(set(y for x,y in horizontal if y >= bottom-0.2))[:ny]
        assert len(xticks) == nx and len(yticks) == ny
        self.xp, self.yp = (xticks[0], xticks[-1]), (yticks[0], yticks[-1])
        self.xv, self.yv = (first_x, last_x), (first_y, last_y)

    def convert(self, x, y):
        def interp(v, p, out):
            return out[0] + (v-p[0])/(p[1]-p[0])*(out[1]-out[0])
        return interp(x,self.xp,self.xv), interp(y,self.yp,self.yv)


def markers(paths, axes, legend):
    series = defaultdict(list)
    for path in paths:
        color = COLORS.get(path.get('stroke'))
        if not color or 'C' not in path.get('d',''):
            continue
        # Matplotlib's symmetric circular Bezier marker starts at its bottom.
        coords = list(map(float, re.findall(NUMBER, path.get('d'))))
        x = (max(coords[::2]) + min(coords[::2]))/2
        y = (max(coords[1::2]) + min(coords[1::2]))/2
        if legend(x,y):
            continue
        a,b = axes.convert(x,y)
        series[color].append((a,10**b))
    return {color:sorted(data) for color,data in series.items()}


def layer_observations(paths):
    axes = Axes(paths, 0,100,0,4e-4,11,5)
    measured = {}
    for path in paths:
        color = COLORS.get(path.get('stroke'))
        pts = lines(path)
        if not color or len(pts)!=36 or pts[0][1] >= 2000:
            continue
        chip = 'comparison' if path.get('stroke-dasharray') else 'primary'
        measured[chip,color] = [axes.convert(x,y) for x,y in pts]
    assert len(measured)==4
    report = {}
    for (chip,page), curve in measured.items():
        x_max, high = max(curve, key=lambda xy:xy[1])
        reference = curve[0][1]
        report[f'{chip}_{page}'] = dict(normalized_peak_depth=x_max, top_RBER=reference, peak_RBER=high,
                                      peak_to_top=high/reference, mean_RBER=fmean(y for _,y in curve),
                                      points=curve)
    assert 20 < report['primary_MSB']['peak_to_top'] < 22
    return report


def p_e_observations(paths):
    axes = Axes(paths, 0,16000,-6,-2,9,5)
    # Legend dots sit above the measured curve at low P/E. One dot for each color.
    rows = markers(paths, axes, lambda x,y: x < 1100 and y>1500)
    report = {}
    for color, points in rows.items():
        assert len(points)==14
        rounded = [(round(x/1000)*1000,y) for x,y in points]
        assert all(abs(x-a)<2 for (x,_),(a,_) in zip(points,rounded))
        levels=dict(rounded)
        report[color]=dict(points=rounded, at_50min_10k_to_0_ratio=levels[10000]/levels[0],
                           at_50min_16k_to_0_ratio=levels[16000]/levels[0])
    return report


def rber_from_table(page, pec, t):
    a,b,c,d = TABLE2[page]
    return math.exp((a*pec+b)*math.log(t) + c*pec+d)


def rel_errors(actual, pred):
    errors = [abs(a-b)/a for a,b in zip(actual, pred, strict=True)]
    return dict(mean=fmean(errors), max=max(errors))


def retention_observations(paths):
    axes = Axes(paths,2,7,-5,-3,6,3)
    rows = markers(paths, axes, lambda x,y:x<1000)  # markers for legend occur before first observation
    out = {}
    for page, points in rows.items():
        sec = [10**x for x,_ in points]
        rber = [y for _,y in points]
        assert len(sec)==9 and 410<sec[0]<450 and 23<sec[-1]/86400<25
        all_fit = linear_regression(list(map(math.log,sec)),list(map(math.log,rber)))
        train,test = range(0,9,2),range(1,9,2)
        fit = linear_regression([math.log(sec[i]) for i in train], [math.log(rber[i]) for i in train])
        pred = [math.exp(fit.intercept + fit.slope*math.log(sec[i])) for i in test]
        other = 'MSB' if page=='LSB' else 'LSB'
        gain_early, gain_late = (rber[1]-rber[0])/(sec[1]-sec[0]), (rber[-1]-rber[-2])/(sec[-1]-sec[-2])
        out[page] = dict(points_s_RBER=list(zip(sec,rber)), loglog_fit=dict(slope=all_fit.slope,
                         intercept=all_fit.intercept), table_label_slope_10k=TABLE2[page][0]*10000+TABLE2[page][1],
                         relative_error_same_table_label=rel_errors(rber,[rber_from_table(page,10000,t) for t in sec]),
                         relative_error_other_table_label=rel_errors(rber,[rber_from_table(other,10000,t) for t in sec]),
                         relative_error_odd_index_holdout=rel_errors([rber[i] for i in test],pred),
                         final_to_initial_RBER=rber[-1]/rber[0], early_to_late_secant_RBER_per_s=gain_early/gain_late)
    assert out['MSB']['loglog_fit']['slope'] > out['LSB']['loglog_fit']['slope']
    assert out['MSB']['table_label_slope_10k'] < out['LSB']['table_label_slope_10k']
    return out


def thermal_crossover(paths):
    axes = Axes(paths,-1,4,-5,-1,6,5)
    colors = {'rgb(100%, 50%, 50%)':70, BLACK:0}
    curves = {}
    for p in paths:
        temp = colors.get(p.get('stroke'))
        points = lines(p)
        if temp is not None and len(points)==24:
            assert temp not in curves
            curves[temp] = [axes.convert(x,y) for x,y in points]
    assert set(curves)=={0,70}
    def evaluate(curve,t):
        # Interpolate along the drawn line on the authors' log/log axes.
        for (x,y),(a,b) in zip(curve,curve[1:]):
            if x <= math.log10(t) <= a:
                return 10**(y+(b-y)*(math.log10(t)-x)/(a-x))
        raise ValueError('target time outside the published curve')
    sampled = {}
    for t in (5,1000):
        low,high = [evaluate(curves[temp],t) for temp in (0,70)]
        sampled[t] = dict(cold_RBER=low, hot_RBER=high, hot_to_cold=high/low)
    assert sampled[5]['hot_to_cold']<1 and sampled[1000]['hot_to_cold']>1
    return dict(source=HEATWATCH,pdf_sha256=HEAT_SHA,cycles=10000,temperature_C=[0,70],
                samples_at_seconds=sampled, points_s_RBER_by_temp={
                    t:[(10**x,10**y) for x,y in c] for t,c in curves.items()})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('pdf',type=Path)
    ap.add_argument('--heatwatch',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    assert hashlib.sha256(args.pdf.read_bytes()).hexdigest()==SHA, 'unexpected paper revision'
    assert hashlib.sha256(args.heatwatch.read_bytes()).hexdigest()==HEAT_SHA, 'unexpected HeatWatch revision'
    with tempfile.TemporaryDirectory() as work:
        figures={page:graph(args.pdf,Path(work),page,transform) for page,transform in PLOTS.items()}
        temperature_paths = graph(args.heatwatch,Path(work),7,'292.6172)')
        result=dict(source=SOURCE,pdf_sha256=SHA,source_units='seconds, normalized wordline depth, raw bit error fraction',
                    plot5b_layers=layer_observations(figures[7]),plot18b_cycling=p_e_observations(figures[22]),
                    plot23b_retention=retention_observations(figures[25]),published_table2=TABLE2,
                    heatwatch_plot7=thermal_crossover(temperature_paths))
        args.out.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
