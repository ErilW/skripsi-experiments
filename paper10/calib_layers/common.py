"""Konstanta + path bersama untuk test lapis kalibrasi (calib_layers)."""
import os
WS = "/home/hatch/workspace"
GT = {"L01":14.23,"L02":15.4,"L03":3.4,"L04":6.4,"L05":13.26,"L06":7.29,
      "L07":10.30,"L08":10.87,"L09":5.4,"L10":8.3,"L11":12.3}
MMPP = {"webcam_4K":0.10103,"webcam_2K":0.15189,"webcam_1080":0.20175,
        "webcam_720":0.30400,"X7":0.12087,"X3":0.05618,"IP17":0.06729,
        "webcam_4K_44cm":0.11372}
def tol(gt):
    return 0.05 if gt < 5 else (0.10 if gt <= 10 else 0.20)
# camera -> {photo_id(str) -> full photo path}
PHOTOS = {
 "webcam_4K": {"1046":"hr_test_20261119/drive/4k/capture_3840x2160_20261118_001046.png",
               "1057":"hr_test_20261119/drive/4k/capture_3840x2160_20261118_001057.png",
               "1104":"hr_test_20261119/drive/4k/capture_3840x2160_20261118_001104.png",
               "1110":"hr_test_20261119/drive/4k/capture_3840x2160_20261118_001110.png"},
 "webcam_1080": {"235520":"hr_test_20261119/drive/1080/capture_1920x1080_20261117_235520.png",
               "235527":"hr_test_20261119/drive/1080/capture_1920x1080_20261117_235527.png",
               "235621":"hr_test_20261119/drive/1080/capture_1920x1080_20261117_235621.png",
               "235628":"hr_test_20261119/drive/1080/capture_1920x1080_20261117_235628.png"},
 "webcam_2K": {"538":"hr_test_20261119/drive/2k/capture_2560x1440_20261118_000538.png",
               "548":"hr_test_20261119/drive/2k/capture_2560x1440_20261118_000548.png",
               "556":"hr_test_20261119/drive/2k/capture_2560x1440_20261118_000556.png",
               "605":"hr_test_20261119/drive/2k/capture_2560x1440_20261118_000605.png"},
 "webcam_720": {"235302":"hr_test_20261119/drive/720/capture_1280x720_20261117_235302.png",
               "235320":"hr_test_20261119/drive/720/capture_1280x720_20261117_235320.png",
               "235330":"hr_test_20261119/drive/720/capture_1280x720_20261117_235330.png",
               "235338":"hr_test_20261119/drive/720/capture_1280x720_20261117_235338.png"},
 "webcam_4K_44cm": {"213426":"exp_30nov/data/44cm/capture_3840x2160_20261129_213426.png",
               "213433":"exp_30nov/data/44cm/capture_3840x2160_20261129_213433.png",
               "213438":"exp_30nov/data/44cm/capture_3840x2160_20261129_213438.png",
               "213444":"exp_30nov/data/44cm/capture_3840x2160_20261129_213444.png"},
 "IP17": {"1795257144834":"hr_test_20261121_hp/ip17_png/1795257144834.png",
               "1795257144933":"hr_test_20261121_hp/ip17_png/1795257144933.png",
               "1795257145037":"hr_test_20261121_hp/ip17_png/1795257145037.png",
               "1795257145373":"hr_test_20261121_hp/ip17_png/1795257145373.png"},
 "X3": {"1795253041343":"hr_test_20261121_hp/x3/jpg_1795253041343.jpg",
               "1795253041471":"hr_test_20261121_hp/x3/jpg_1795253041471.jpg"},
 "X7": {"1795252271471":"hr_test_20261121_hp/x7/jpg_1795252271471.jpg",
               "1795252271654":"hr_test_20261121_hp/x7/jpg_1795252271654.jpg",
               "1795252271731":"hr_test_20261121_hp/x7/jpg_1795252271731.jpg",
               "1795252271784":"hr_test_20261121_hp/x7/jpg_1795252271784.jpg"},
}
CROP_DIR = {"webcam_4K_44cm": "exp_30nov/data/44cm/crops"}
def crop_path(camera, fname):
    if camera == "webcam_4K_44cm":
        return os.path.join(WS, "exp_30nov/data/44cm/crops", fname)
    return os.path.join(WS, "skripsi-clean/data/plat", camera, fname)
def photo_path(camera, photo_id):
    return os.path.join(WS, PHOTOS[camera][str(photo_id)])
