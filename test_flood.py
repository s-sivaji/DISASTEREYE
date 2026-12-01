
from PIL import Image
from modules.flood_detection import detect_flood

image = Image.open("flood_test.jpg")

result = detect_flood(image)

if result["success"]:
    print("Flood analysis completed!")
    print("Water percentage:", result["water_percentage"], "%")
    print("Water classes:", result["water_classes"])

    result["overlay"].save("flood_result.png")
    result["mask"].save("flood_mask.png")

    print("Results saved successfully!")
else:
    print("Error:", result["message"])
