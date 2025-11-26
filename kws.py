from __future__ import annotations

import argparse
import math
import os
import pickle
import re
import xml.etree.ElementTree as ET
import numpy as np
import matplotlib.pyplot as plt

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple
from PIL import Image, ImageDraw, ImageOps



IMAGES = Path("images")
LOCS = Path("locations")


def read_keywords(path: Path) -> List[str]:
	return [l for l in path.read_text(encoding="utf8").splitlines()]


def read_list(path: Path) -> List[str]:
	return [l for l in path.read_text(encoding="utf8").splitlines()]

def load_transcriptions(path: Path) -> Dict[str, str]:
	# returns mapping word_id -> transcription (normalized: remove dashes)
	d: Dict[str, str] = {}
	for line in path.read_text(encoding="utf8").splitlines():
		parts = line.split("\t")
		if len(parts) < 2:
			continue
		wid, transcription = parts[0], parts[1]
		# remove dash separators
		normalized = transcription.replace("-", "")
		d[wid] = normalized
	return d


_CMD_NUM = re.compile(r"-?\d+\.?\d*")

def parse_svg_polygons(svg_path: Path) -> Dict[str, List[Tuple[float, float]]]:
	"""Parse SVG and return polygons by id."""
	"""Uses ElementTree to parse `<path>` elements and extract their `id` and `d`"""
	
	out: Dict[str, List[Tuple[float, float]]] = {}
	tree = ET.parse(str(svg_path))
	root = tree.getroot()
	
	for elem in root.iter():
		if not isinstance(elem.tag, str):
			continue
		if not elem.tag.lower().endswith('path'):
			continue

		pathid = elem.get('id')
		d = elem.get('d')
		if not pathid or not d:
			continue

		nums = [float(x) for x in _CMD_NUM.findall(d)]
		out[pathid] = [(nums[i], nums[i + 1]) for i in range(0, len(nums), 2)]
	return out
	


def polygon_bbox(pts: List[Tuple[float, float]]) -> Tuple[int, int, int, int]:
	xs = [p[0] for p in pts]
	ys = [p[1] for p in pts]
	minx, maxx = int(math.floor(min(xs))), int(math.ceil(max(xs)))
	miny, maxy = int(math.floor(min(ys))), int(math.ceil(max(ys)))
	return minx, miny, maxx, maxy


def crop_by_polygon(img: Image.Image, polygon: List[Tuple[float, float]]) -> Image.Image:
	if not polygon:
		return img.copy()
	minx, miny, maxx, maxy = polygon_bbox(polygon)
	# crop and apply mask
	crop = img.crop((minx, miny, maxx, maxy)).convert("L")
	# shift polygon to local coords
	local = [(x - minx, y - miny) for x, y in polygon]
	mask = Image.new("L", crop.size, 0)
	ImageDraw.Draw(mask).polygon(local, fill=255)
	# paste over white background
	bg = Image.new("L", crop.size, 255)
	bg.paste(crop, mask=mask)
	return bg


def otsu_threshold(arr: np.ndarray) -> int:
	# 2D grayscale 0-255
	hist, _ = np.histogram(arr.ravel(), bins=256, range=(0, 255))
	total = arr.size
	sum_all = np.dot(np.arange(256), hist)
	sumB = 0.0
	wB = 0.0
	maxvar = 0.0
	thresh = 0
	for i in range(256):
		wB += hist[i]
		if wB == 0:
			continue
		wF = total - wB
		if wF == 0:
			break
		sumB += i * hist[i]
		mB = sumB / wB
		mF = (sum_all - sumB) / wF
		varBetween = wB * wF * (mB - mF) ** 2
		if varBetween > maxvar:
			maxvar = varBetween
			thresh = i
	return thresh


def binarize_pil(pilimg: Image.Image) -> np.ndarray:
	g = pilimg.convert("L")
	arr = np.array(g)
	t = otsu_threshold(arr)
	# 1 for ink, 0 for background
	bw = (arr <= t).astype(np.uint8)
	return bw


def extract_sliding_features(bw: np.ndarray) -> np.ndarray:
	"""Extract column features. Returns (M=7 feats, width) matrix"""
	"""
	Features per column:
	- upper contour
	- lower contour
	- transitions 
	- black_fraction
	- black_between
	- lc_diff
	- uc_diff
	"""
	H, W = bw.shape
	if W == 0:
		return np.zeros((7, 0), dtype=float)
	uc = np.full(W, H, dtype=float) # (y index of first black pixel, 0..H-1; H if none)
	lc = np.zeros(W, dtype=float) # (y index of last black pixel)
	transitions = np.zeros(W, dtype=float) # (number of black-white transitions along column)
	black_frac = np.zeros(W, dtype=float) # (black pixels / H)
	black_between = np.zeros(W, dtype=float) # (black pixels between upper and lower countours)
	for x in range(W):
		col = bw[:, x]
		blacks = np.where(col > 0)[0]
		if blacks.size:
			uc[x] = float(blacks[0])
			lc[x] = float(blacks[-1])
			segment = col[int(uc[x]) : int(lc[x]) + 1]
			black_between[x] = float(segment.sum()) / max(1.0, segment.size)
		else:
			uc[x] = float(H)
			lc[x] = 0.0
			black_between[x] = 0.0
		# transitions along column (count edges)
		transitions[x] = float(np.sum(np.abs(np.diff(col))))
		black_frac[x] = float(col.sum()) / float(H)
	
	# gradients
	lc_diff = np.zeros(W, dtype=float) # (difference of lower contour to previous column)
	uc_diff = np.zeros(W, dtype=float) # (difference of upper contour to previous column)
	lc_diff[1:] = lc[1:] - lc[:-1]
	uc_diff[1:] = uc[1:] - uc[:-1]
	feats = np.vstack([uc, lc, transitions, black_frac, black_between, lc_diff, uc_diff])
	
 	# feature to z-normalisation (per word)
	mu = feats.mean(axis=1, keepdims=True)
	s = feats.std(axis=1, keepdims=True)
	s[s == 0] = 1.0
	feats = (feats - mu) / s
	return feats


def dtw_distance(a: np.ndarray, b: np.ndarray, window: int = 0, max_cost: float | None = None) -> float:
	"""DTW distance with optional Sakoe-Chiba Band and early-abandon"""
	"""
	a: query matrix (M, N), b: keyword matrix (M, K)
	window: Sakoe-Chiba window in number of columns. If 0 do full DP.
	max_cost: if provided, abort and return +inf when partial cost exceeds this threshold.
	"""
	if a.size == 0 or b.size == 0:
		return float('inf')
	_, N = a.shape
	_, K = b.shape
 
	# If window is given, ensure it covers the length difference at least
	if window and window < abs(N - K):
		window = abs(N - K)

	# cost matrix. Fill with inf.
	cost = np.full((N + 1, K + 1), np.inf, dtype=float)
	cost[0, 0] = 0.0

	# Banded DP (Sakoe-Chiba)
	for i in range(1, N + 1):
		jstart = max(1, i - window)
		jend = min(K, i + window)
		row_min = np.inf
		for j in range(jstart, jend + 1):
			d = np.linalg.norm(a[:, i - 1] - b[:, j - 1])
			# valid predecessors are within band as well, out of band remain inf
			c1 = cost[i - 1, j]
			c2 = cost[i, j - 1]
			c3 = cost[i - 1, j - 1]
			cost[i, j] = d + min(c1, c2, c3)
			if cost[i, j] < row_min:
				row_min = cost[i, j]
		# early abandonment: if the best cell in this processed row is already above max_cost
		if max_cost is not None and row_min > max_cost:
			return float('inf')

	return float(cost[N, K])


def make_features_cache(cache_path: Path, force: bool = False, resize_w: int = 0, resize_h: int = 0) -> Dict[str, Dict]:
	if cache_path.exists() and not force:
		try:
			return pickle.loads(cache_path.read_bytes())
		except Exception:
			pass
	print("Building feature cache...")
	trans = load_transcriptions(Path("transcription.tsv"))
	svg_cache: Dict[str, Dict] = {}
	
	for svg_file in LOCS.glob("*.svg"):
		docid = svg_file.stem
		svg_cache[docid] = parse_svg_polygons(svg_file)

	# we'll build features for the words that appear in train or validation sets
	docs_train = read_list(Path("train.tsv"))
	docs_val = read_list(Path("validation.tsv"))
	wanted_docs = set(docs_train + docs_val)

	features: Dict[str, Dict] = {}
	for doc in sorted(wanted_docs):
		img_path = IMAGES / f"{doc}.jpg"
		polygons = svg_cache.get(doc, {})
		print(f"Processing doc {doc}: image exists={img_path.exists()}, polygons={len(polygons)}")
		if not img_path.exists():
			continue
		img = Image.open(img_path).convert("RGB")
		for wid, poly in polygons.items():
			# crop, resize, binarize and create feature matrix for each word
			try:
				crop = crop_by_polygon(img, poly)
				# optional resize normalization: if both dims > 0
				if resize_w > 0 and resize_h > 0:
					crop = crop.resize((resize_w, resize_h), Image.LANCZOS)
				bw = binarize_pil(crop)
				feats = extract_sliding_features(bw)
				features[wid] = {
					"features": feats,
					"transcription": trans.get(wid, ""),
				}
			except Exception as e:
				print(f"  failed {wid}: {e}")

	cache_path.write_bytes(pickle.dumps(features))
	return features


def evaluate(topk: List[int] = [1, 2, 3], cache_path: Path = Path("features_cache.pkl"), window: int = 0, resize_w: int = 0, resize_h: int = 0, plot_path: str = "") -> None:
	feats = make_features_cache(cache_path, resize_w=resize_w, resize_h=resize_h)
	keywords = read_keywords(Path("keywords.tsv"))
	keywords_set = set([k.replace("-", "") for k in keywords])

	# collect train key instances
	train_docs = read_list(Path("train.tsv"))
	val_docs = read_list(Path("validation.tsv"))
	train_instances = []  # list (wid, transcription, features)
	queries = []
	for wid, info in feats.items():
		doc = wid.split("-")[0]
		if info["transcription"] in keywords_set:
			if doc in train_docs:
				train_instances.append((wid, info["transcription"], info["features"]))
			elif doc in val_docs:
				queries.append((wid, info["transcription"], info["features"]))

	if not queries:
		print("No validation keyword queries found. Exiting.")
		return

	print(f"Train keyword instances: {len(train_instances)}")
	print(f"Validation queries: {len(queries)}")

	# compute distances for each query
	results = []
	for qid, qtrans, qfeat in queries:
		dists = []
		best_so_far = float('inf')
		for tid, ttrans, tfeat in train_instances:
			# pass current best as max_cost to allow early abandonment
			d = dtw_distance(qfeat, tfeat, window=window, max_cost=best_so_far)
			# update best for pruning
			if d < best_so_far:
				best_so_far = d
			dists.append((tid, ttrans, d))
		dists.sort(key=lambda x: x[2])
		results.append((qid, qtrans, dists))

	# Build list across all query candidate pairs
	pairs = []
	for qid, qtrans, dists in results:
		for tid, ttrans, d in dists:
			is_rel = 1 if ttrans == qtrans else 0
			pairs.append((d, is_rel))
	if pairs:
		pairs.sort(key=lambda x: x[0])
		labels = np.array([p[1] for p in pairs], dtype=int)
		total_rel = int(labels.sum()) # total number of relevant pairs
		if total_rel > 0:
			cum_true = np.cumsum(labels)
			prec = cum_true / (np.arange(1, len(labels) + 1))
			rec = cum_true / float(total_rel)
			
			ap = float(np.sum(prec[labels == 1]) / float(total_rel))
			print(f"\nAverage Precision (AP): {ap:.4f}")
			plt.figure(figsize=(6, 6))
			plt.step(rec, prec, where='post')
			plt.fill_between(rec, prec, step='post', alpha=0.2)
			plt.xlabel('Recall')
			plt.ylabel('Precision')
			plt.title(f'Precision-Recall curve (AP={ap:.3f})')
			plt.grid(True)
			plt.savefig(plot_path, bbox_inches='tight', dpi=150)
		else:
			print("No relevant pairs found — cannot computecurve")
	else:
		print("No pairs to compute curve from")

	# evaluate top-k per-word TP/FP/FN
	tp_total = {k: 0 for k in topk}  # true positives retrieved in top-k across all queries
	fp_total = {k: 0 for k in topk}  # false positives (not relevant retrieved in top-k)
	fn_total = {k: 0 for k in topk}  # false negatives (relevant items missed in top-k)

	per_word = {kw: {"queries": 0,
	                 "tp": {k: 0 for k in topk},
	                 "fp": {k: 0 for k in topk},
	                 "fn": {k: 0 for k in topk},
	                 "train_count": 0}
	            for kw in keywords_set}

	# count training instances per keyword
	for _, ttrans, _ in train_instances:
		if ttrans in per_word:
			per_word[ttrans]["train_count"] += 1

	# iterate queries and compute TP/FP/FN per top-k
	for qid, qtrans, dists in results:
		train_count_for_q = per_word.get(qtrans, {}).get("train_count", 0)
		if qtrans in per_word:
			per_word[qtrans]["queries"] += 1

		for k in topk:
			topk_list = dists[:k]
			tp_k = sum(1 for (_, ttrans, _) in topk_list if ttrans == qtrans)
			fp_k = k - tp_k
			fn_k = max(0, train_count_for_q - tp_k)

			tp_total[k] += tp_k
			fp_total[k] += fp_k
			fn_total[k] += fn_k

			if qtrans in per_word:
				per_word[qtrans]["tp"][k] += tp_k
				per_word[qtrans]["fp"][k] += fp_k
				per_word[qtrans]["fn"][k] += fn_k

	Q = len(results)
	print("\nEvaluation summary (TP/FP/FN, Precision and Recall):")
	for k in topk:
		tp = tp_total[k]
		fp = fp_total[k]
		fn = fn_total[k]
		prec = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
		rec = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
		print(f" - Top-{k}: TP={tp}, FP={fp}, FN={fn}, Precision={prec:.3f}, Recall={rec:.3f}")

	# per word report
	print("\nPer word report:")
	ks = sorted(per_word.items(), key=lambda kv: kv[1]["queries"], reverse=True)
	for kw, stats in ks:
		qcount = stats["queries"]
		if qcount == 0:
			continue
		train_count = stats["train_count"]
		line = f" - {kw}: queries={qcount}, keys={train_count}" # validation, training instances
		for k in topk:
			tp = stats["tp"][k]
			fp = stats["fp"][k]
			fn = stats["fn"][k]
			prec = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
			rec = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
			line += f"\n\t TP={tp}, FP={fp}, FN={fn}\n\t P@{k}={prec:.3f}, R@{k}={rec:.3f}"
		print(line)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--cache", default=Path("features_cache.pkl"))
	ap.add_argument("--force", action="store_true", help="Rebuild feature cache")
	ap.add_argument("--topk", type=list, default=[1, 2, 3, 5], help="Top-k for reporting")
	ap.add_argument("--window", type=int, default=20, help="Sakoe-Chiba window (columns). 0 = no band")
	ap.add_argument("--resize-width", type=int, default=100, help="Resize cropped words to this width (px). Use with --resize-height to normalize sequence lengths.")
	ap.add_argument("--resize-height", type=int, default=100, help="Resize cropped words to this height (px). Use with --resize-width to normalize sequence lengths.")
	ap.add_argument("--plot-path", default=Path("curve.png"), help="File path to save pooled Precision-Recall curve")
	args = ap.parse_args()
 
	cache_path = Path(args.cache)
	if args.force and cache_path.exists():
		cache_path.unlink()
  
	evaluate(topk=args.topk, cache_path=cache_path, window=args.window, resize_w=args.resize_width, resize_h=args.resize_height, plot_path=args.plot_path)


if __name__ == "__main__":
	main()
