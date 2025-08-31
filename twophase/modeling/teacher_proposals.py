import torch
from detectron2.structures import Boxes, Instances

def get_teacher_proposals(roi_teach):
    """cnd"""

    gt_boxes = [x.pred_boxes for x in roi_teach]
    gt_classes = [x.pred_classes for x in roi_teach]
    num_gts = [len(x.pred_boxes) for x in roi_teach]
    scores = [x.scores for x in roi_teach]

    max_gt_num = max(num_gts)
    if max_gt_num == 0:
        return None, max_gt_num

    new_targets = []
    for i, instance in enumerate(roi_teach):
        new_instance = Instances(image_size=instance.image_size)
        new_instance.proposal_boxes = Boxes(gt_boxes[i].tensor)
        new_instance.gt_classes = gt_classes[i]
        new_instance.scores = scores[i]

        new_targets.append(new_instance)

    return new_targets, max_gt_num