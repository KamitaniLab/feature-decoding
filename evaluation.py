'''Feature decoding evaluation.'''


import ctypes
import gc
from itertools import product
import os
import re

from bdpy.dataform import Features, DecodedFeatures, SQLite3KeyValueStore
from bdpy.evals.metrics import profile_correlation, pattern_correlation, pairwise_identification
from bdpy.pipeline.config import init_hydra_cfg
import hdf5storage
import numpy as np
import pandas as pd


libc = ctypes.CDLL("libc.so.6")
libc.malloc_trim.argtypes = [ctypes.c_size_t]
libc.malloc_trim.restype = ctypes.c_int


# Main #######################################################################

class ResultsStore(SQLite3KeyValueStore):
    """Results store for feature decoding evaluation."""
    pass


def featdec_eval(
        decoded_feature_path,
        true_feature_path,
        output_file='./evaluation.db',
        subjects=None,
        rois=None,
        layers=None,
        feature_index_file=None,
        feature_decoder_path=None,
        average_sample=True,
):
    '''Evaluation of feature decoding.

    Input:

    - deocded_feature_path
    - true_feature_path

    Output:

    - output_file

    Parameters:

    TBA
    '''

    # Display information
    print('Subjects: {}'.format(subjects))
    print('ROIs:     {}'.format(rois))
    print('')
    print('Decoded features: {}'.format(decoded_feature_path))
    print('')
    print('True features (Test): {}'.format(true_feature_path))
    print('')
    print('Layers: {}'.format(layers))
    print('')
    if feature_index_file is not None:
        print('Feature index: {}'.format(feature_index_file))
        print('')

    # Loading data ###########################################################

    # True features
    if feature_index_file is not None:
        features_test = Features(true_feature_path, feature_index=feature_index_file)
    else:
        features_test = Features(true_feature_path)

    # Decoded features
    decoded_features = DecodedFeatures(decoded_feature_path)

    # Metrics ################################################################
    metrics = ['profile_correlation', 'pattern_correlation', 'identification_accuracy']

    # Evaluating decoding performances #######################################

    if os.path.exists(output_file):
        print('Loading {}'.format(output_file))
        results_db = ResultsStore(output_file)
    else:
        print('Creating new evaluation result store')
        keys = ["layer", "subject", "roi", "metric"]
        results_db = ResultsStore(output_file, keys=keys)

    for layer in np.random.permutation(layers):
        print('Layer: {}'.format(layer))

        # Check if all subject/roi/metric combos for this layer are already done
        # BEFORE loading true_y into RAM
        if all(
            results_db.exists(layer=layer, subject=s, roi=r, metric=m)
            for s, r in product(subjects, rois)
            for m in metrics
        ):
            print('Layer already done. Skipped.')
            continue

        true_y = features_test.get(layer=layer).astype(np.float32, copy=False)
        true_labels = features_test.labels

        for subject, roi in np.random.permutation(list(product(subjects, rois))):
            print('Subject: {} - ROI: {}'.format(subject, roi))

            exists = all(
                results_db.exists(layer=layer, subject=subject, roi=roi, metric=m)
                for m in metrics
            )
            if exists:
                print('Already done. Skipped.')
                continue

            # Load decoded features as float32
            pred_y = decoded_features.get(layer=layer, subject=subject, roi=roi).astype(np.float32, copy=False)
            pred_labels = decoded_features.selected_label

            if not average_sample:
                pred_labels = [re.match(r'sample\\d*-(.*)', x).group(1) for x in pred_labels]

            if not np.array_equal(pred_labels, true_labels):
                y_index = [np.where(np.array(true_labels) == x)[0][0] for x in pred_labels]
                true_y_sorted = true_y[y_index]
            else:
                true_y_sorted = true_y

            # Load Y mean and SD
            # Proposed by Ken Shirakawa. See https://github.com/KamitaniLab/brain-decoding-cookbook/issues/13.
            norm_param_dir = os.path.join(
                feature_decoder_path,
                layer, subject, roi,
                'model'
            )

            train_y_mean = hdf5storage.loadmat(os.path.join(norm_param_dir, 'y_mean.mat'))['y_mean'].astype(np.float32, copy=False)
            train_y_std = hdf5storage.loadmat(os.path.join(norm_param_dir, 'y_norm.mat'))['y_norm'].astype(np.float32, copy=False)

            # Evaluation ---------------------------

            # Profile correlation
            if not results_db.exists(layer=layer, subject=subject, roi=roi, metric='profile_correlation'):
                results_db.set(layer=layer, subject=subject, roi=roi, metric='profile_correlation', value=np.array([]))
                r_prof = profile_correlation(pred_y, true_y_sorted)
                results_db.set(layer=layer, subject=subject, roi=roi, metric='profile_correlation', value=r_prof)
                print('Mean profile correlation:     {}'.format(np.nanmean(r_prof)))
                del r_prof

            # Pattern correlation
            if not results_db.exists(layer=layer, subject=subject, roi=roi, metric='pattern_correlation'):
                results_db.set(layer=layer, subject=subject, roi=roi, metric='pattern_correlation', value=np.array([]))
                r_patt = pattern_correlation(pred_y, true_y_sorted, mean=train_y_mean, std=train_y_std)
                results_db.set(layer=layer, subject=subject, roi=roi, metric='pattern_correlation', value=r_patt)
                print('Mean pattern correlation:     {}'.format(np.nanmean(r_patt)))
                del r_patt

            # Pair-wise identification accuracy
            if not results_db.exists(layer=layer, subject=subject, roi=roi, metric='identification_accuracy'):
                results_db.set(layer=layer, subject=subject, roi=roi, metric='identification_accuracy', value=np.array([]))
                if average_sample:
                    ident = pairwise_identification(pred_y, true_y_sorted)
                else:
                    ident = pairwise_identification(pred_y, true_y, single_trial=True, pred_labels=pred_labels, true_labels=true_labels)
                results_db.set(layer=layer, subject=subject, roi=roi, metric='identification_accuracy', value=ident)
                print('Mean identification accuracy: {}'.format(np.nanmean(ident)))
                del ident

            # Free per-subject arrays immediately
            del pred_y, true_y_sorted, train_y_mean, train_y_std
            gc.collect()

        # Free layer array BEFORE loading the next layer
        del true_y
        gc.collect()
        libc.malloc_trim(0)

    print('All done')

    return output_file


# Entry point ################################################################

if __name__ == '__main__':

    cfg = init_hydra_cfg()

    decoded_feature_path = cfg["decoded_feature"]["path"]
    gt_feature_path      = cfg["decoded_feature"]["features"]["paths"][0]  # FIXME

    feature_decoder_path = cfg["decoded_feature"]["decoder"]["path"]
    subjects = [s["name"] for s in cfg["decoded_feature"]["fmri"]["subjects"]]
    rois = [r["name"] for r in cfg["decoded_feature"]["fmri"]["rois"]]
    layers = cfg["decoded_feature"]["features"]["layers"]

    feature_index_file = cfg.decoder.features.get("index_file", None)
    average_sample = cfg["decoded_feature"]["parameters"]["average_sample"]

    featdec_eval(
        decoded_feature_path,
        gt_feature_path,
        output_file=os.path.join(decoded_feature_path, 'evaluation.db'),
        subjects=subjects,
        rois=rois,
        layers=layers,
        feature_index_file=feature_index_file,
        feature_decoder_path=feature_decoder_path,
        average_sample=average_sample
    )
