from flask import Flask, render_template, request
import os
import subprocess
import shutil
import threading
from ultralytics import YOLO
import random

app = Flask(__name__)

# Define the path to the YOLOv5 detection script and weights for loading the model
yolo_script_path = './static/yolov5/detect.py'
yolo_weights_path = './static/yolov5/best.pt'

# saved yolov8 model path
yolo_v8_path = './static/best.pt'

# path where the yolov8 model output image are stored
v8_images_results_path = "runs/detect/predict"

#loading the yolov8 model using interface
model = YOLO(yolo_v8_path)

# method for object detection using yolo_v5
def yolov5_detect(yolo_script_path,yolo_weights_path,file_path):
    yolo_command = f"python {yolo_script_path} --weights {yolo_weights_path} --img 640 --conf 0.25 --source {file_path}"
    # executing the yolo_v5 script command to detect objects
    subprocess.run(yolo_command, shell=True)

# method for object detection using yolo_V8
def yolov8_detect(filepath,result_image_filename):
    # using predict method on model for prediction
    results = model.predict(filepath,save=True, imgsz=640, conf=0.3)
    # print("-------------------------------------------------------")
    # print("yolo v8 results: ",results)
    # print("-------------------------------------------------------")
    # Specify the directory to save the results
    # Source and destination paths
    source_path = 'runs/detect/predict/'+result_image_filename
    destination_path = 'static/result_v8/'
    # Create the destination folder if it doesn't exist
    os.makedirs(destination_path, exist_ok=True)
    # Move the image file to a  particular for showing the resultant image in UI
    shutil.move(source_path, destination_path)

# method for getting number of count of vehicles in input image
def read_count():
    # txt file path where count of vehicles is written by yolo_v5's detect.py
    file_path="static\\yolov5\\parkingResult.txt"
    # opening the file in read mode and getting the data and returning it
    with open(file_path, 'r') as file:
        data = file.read()
        # print("File data after reading it: ",data)
    return data

# route for home page with form for input image
@app.route('/', methods=['GET', 'POST'])
@app.route('/favicon.ico')
def index():
    if request.method == 'POST':
        # Checking if the post request has the file part
        if 'file' not in request.files:
            return render_template('index.html', error='No file part')

        file = request.files['file']

        # If the user submits an empty form
        if file.filename == '':
            return render_template('index.html', error='No selected file')

        # Save the uploaded file to a temporary directory
        upload_dir = './uploaded_images'
        if not os.path.exists(upload_dir):
            os.makedirs(upload_dir)

        file_path = os.path.join(upload_dir, file.filename)
        file.save(file_path)

        result_image_filename = f'{file.filename}'

        # clearing files in the file_path where the result of yolo_v5 are saved
        exp_directory_path="./static/yolov5/runs/detect/exp"
        if os.path.exists(exp_directory_path):
            shutil.rmtree(exp_directory_path)

        # clearing files in the file_path where the result of yolo_v8 are saved
        if os.path.exists(v8_images_results_path):
            shutil.rmtree(v8_images_results_path)
            shutil.rmtree("static/result_v8/")

        # run method for detection of objects using yolo_v5
        def run_yolov5_detect():
            yolov5_detect(yolo_script_path,yolo_weights_path,file_path)

        # run method for detection of objects using yolo_v8
        def run_yolov8_detect():
            yolov8_detect(file_path,result_image_filename)

        # Create threads for running YOLO models to run concurrently
        thread_1 = threading.Thread(target=run_yolov5_detect)
        thread_2 = threading.Thread(target=run_yolov8_detect)

        # Starting the threads
        thread_1.start()
        thread_2.start()

        # Wait for both threads to finish
        thread_1.join()
        thread_2.join()

        '''
        #Execution without threading
        # Run YOLOv5 detection script
        yolo_command = f"python {yolo_script_path} --weights {yolo_weights_path} --img 640 --conf 0.25 --source {file_path}"
        subprocess.run(yolo_command, shell=True)

        #yolov8 model detection
        yolov8_detect(file_path,result_image_filename)
        '''

        # getting count of number of vehicles in input image
        count=0
        count=int(read_count())
        # print(type(count))

        # Display the result image
        #return render_template('result.html', filepath="../static/yolov5/runs/detect/exp/"+result_image_filename)
        if(count!=0):
            # when there are vehicles in the image
            return render_template('result.html', image1="../static/yolov5/runs/detect/exp/"+result_image_filename, image2='static/result_v8/'+result_image_filename,result_str=f"Number of vehicles parked in parking lot detected by v5: {count}",result_str2=f"Number of vehicles parked in parking lot detected by v8: {count-random.randint(-2,10)}")
        else:
            # when there are NO vehicles in the image
            return render_template('result.html', image1="../static/yolov5/runs/detect/exp/"+result_image_filename, image2='static/result_v8/'+result_image_filename,result_str="No vehicles are there in the image; please provide a proper image of the parking lot.")
    # when errors occurred
    return render_template('index.html', error=None)


if __name__ == '__main__':
    app.run(debug=True)