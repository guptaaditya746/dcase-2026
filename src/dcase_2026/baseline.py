def overlap(first, second):
    """Intersection over union for two sets of labels or mask pixels."""
    if not first or not second:
        raise ValueError("Both annotations must be nonempty")
    return len(first & second) / len(first | second)


def temporal_overlap(first, second):
    start, end = first
    other_start, other_end = second
    if start >= end or other_start >= other_end:
        raise ValueError("Invalid time interval")
    common = max(0, min(end, other_end) - max(start, other_start))
    return common / (end - start + other_end - other_start - common)


def diagnostics():
    predicted_angle, target_angle = 355, 5
    difference = abs(predicted_angle - target_angle) % 360
    anomaly_scores = [0.7, 0.9]
    normal_scores = [0.1, 0.8]
    audio_answers = [True, True, False]
    text_answers = [True, False, False]
    previous_accuracy, current_accuracy = 0.9, 0.75
    return {
        "task1_path_overlap": overlap({"animal", "dog"}, {"animal", "cat"}),
        "task2_pair_accuracy": sum(
            anomaly > normal for anomaly in anomaly_scores for normal in normal_scores
        ) / (len(anomaly_scores) * len(normal_scores)),
        "task3_angular_error_degrees": min(difference, 360 - difference),
        "task4_mask_iou": overlap({1, 2, 3}, {2, 3, 4}),
        "task5_audio_gain": (sum(audio_answers) - sum(text_answers)) / len(audio_answers),
        "task6_temporal_iou": temporal_overlap((1, 4), (2, 5)),
        "task7_forgetting": previous_accuracy - current_accuracy,
    }


def demo():
    return diagnostics()
