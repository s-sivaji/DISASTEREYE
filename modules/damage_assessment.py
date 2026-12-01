
import cv2
import numpy as np
from PIL import Image

def assess_damage(before, after):
    try:
        before = np.array(Image.open(before).convert("RGB"))
        after = np.array(Image.open(after).convert("RGB"))

        after = cv2.resize(
            after, (before.shape[1], before.shape[0])
        )

        difference = cv2.absdiff(before, after)
        gray = cv2.cvtColor(
            difference, cv2.COLOR_RGB2GRAY
        )

        _, mask = cv2.threshold(
            gray, 30, 255, cv2.THRESH_BINARY
        )

        percentage = (np.count_nonzero(mask) /
                      mask.size) * 100

        heatmap = cv2.applyColorMap(
            gray, cv2.COLORMAP_JET
        )

        return {
            "success": True,
            "change_percentage": round(percentage, 2),
            "heatmap": Image.fromarray(
                cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            ),
            "mask": Image.fromarray(mask)
        }

    except Exception as e:
        return {"success": False, "message": str(e)}
