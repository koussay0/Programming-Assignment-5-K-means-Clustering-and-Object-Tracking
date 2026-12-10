Assignment 5, Koussay Jaballah (900234021)

pip install -r requirements.txt
python kmeans_segment.py --image kmeans_image.jpg --out-dir results_partA
python track.py --video tracking_clip.mp4 --gt ground_truth.csv --out-dir results_partB
