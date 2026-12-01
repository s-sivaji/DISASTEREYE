
from modules.damage_assessment import assess_damage

result = assess_damage("before.jpg", "after.jpg")

if result["success"]:
    print("Image comparison completed!")
    print("Image change:", result["change_percentage"], "%")
    result["heatmap"].save("damage_heatmap.png")
    result["mask"].save("damage_mask.png")
    print("Results saved!")
else:
    print("Error:", result["message"])
