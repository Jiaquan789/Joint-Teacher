import torch
import torchvision.transforms as T
import numpy as np
from numpy import random as R
import cv2
import random
import scipy.stats as stats


def random_noise_levels():
    """Generates random shot and read noise from a log-log linear distribution."""
    log_min_shot_noise = np.log(0.0001)
    log_max_shot_noise = np.log(0.012)
    log_shot_noise = np.random.uniform(log_min_shot_noise, log_max_shot_noise)
    shot_noise = np.exp(log_shot_noise)

    line = lambda x: 2.18 * x + 1.20
    log_read_noise = line(log_shot_noise) + np.random.normal(scale=0.26)
    # print('shot noise and read noise:', log_shot_noise, log_read_noise)
    read_noise = np.exp(log_read_noise)
    return shot_noise, read_noise


def gray_world_algorithm(image):
    # Input: tensor (H, W, C), [0-1] float
    # Output: same format (H, W, C), [0-1] float

    image_tensor = image.clone().float()

    r_avg = torch.mean(image_tensor[:, :, 0])
    g_avg = torch.mean(image_tensor[:, :, 1])
    b_avg = torch.mean(image_tensor[:, :, 2])

    gray = (r_avg + g_avg + b_avg) / 3

    k_r = gray / r_avg
    k_g = gray / g_avg
    k_b = gray / b_avg

    corrected_image = torch.zeros_like(image_tensor)
    corrected_image[:, :, 0] = image_tensor[:, :, 0] * k_r
    corrected_image[:, :, 1] = image_tensor[:, :, 1] * k_g
    corrected_image[:, :, 2] = image_tensor[:, :, 2] * k_b

    corrected_image = torch.clamp(corrected_image, 0, 1)

    return corrected_image


def add_poisson_noise(image, scaling_factor=255.0, noise_factor=1.0):

    noisy_image = image.clone()

    scaled = noisy_image * scaling_factor
    scaled = scaled / noise_factor

    # 应用泊松采样
    noisy_scaled = torch.poisson(scaled)

    noisy_scaled = noisy_scaled * noise_factor

    noisy_image = noisy_scaled / scaling_factor
    noisy_image = torch.clamp(noisy_image, 0, 1)

    return noisy_image


class NTST:
    def __init__(self):
        self.gaussian = T.GaussianBlur(11, (0.1, 2.0))

    def gaussian_heatmap(self, x, max_iterations=3):
        new_img = x.clone()
        iterations = 0
        while (random.random() > 0.4 or iterations == 0) and iterations < max_iterations:
            sig = torch.randint(low=10, high=50, size=(1,)).cuda()[0]
            image_size = x.shape[1:]
            center = (torch.randint(image_size[0], (1,))[0].cuda(), torch.randint(image_size[1], (1,))[0].cuda())
            x_axis = torch.linspace(0, image_size[0] - 1, image_size[0]).cuda() - center[0]
            y_axis = torch.linspace(0, image_size[1] - 1, image_size[1]).cuda() - center[1]
            xx, yy = torch.meshgrid(x_axis, y_axis)
            kernel = torch.exp(-0.5 * (torch.square(xx) + torch.square(yy)) / torch.square(sig))

            color_choice = torch.randint(0, 3, (1,)).item()
            color_map = {
                0: torch.tensor([255, 0, 0], dtype=torch.uint8).cuda(),  # Red
                1: torch.tensor([0, 255, 0], dtype=torch.uint8).cuda(),  # Green
                2: torch.tensor([255, 255, 255], dtype=torch.uint8).cuda(),  # White
            }
            color = color_map[color_choice]
            for c in range(x.shape[0]):
                new_img[c] = (x[c] * (1 - kernel) + color[c % 3] * kernel).type(torch.uint8)
            iterations += 1
        return new_img

    def aug(self, x):
        for sample in x:
            img1 = sample['image'].cuda()
            low_img = self.Low_Illumination_Degrading(img1)
            if R.random() > 0.5:
                low_img = self.gaussian_heatmap(low_img)
            sample['image'] = low_img.cpu()
        return x

    def apply_ccm(self, image, ccm):
        '''
        The function of apply CCM matrix
        '''
        shape = image.shape
        image = image.view(-1, 3)
        image = torch.tensordot(image, ccm, dims=[[-1], [-1]])
        return image.view(shape)

    def Low_Illumination_Degrading(self, img, safe_invert=False):
        device = img.device
        # config = self.degration_cfg

        transformation_para = {}
        transformation_para['darkness_range'] = (0.01, 1.0)
        transformation_para['gamma_range'] = (2.0, 3.5)
        transformation_para['rgb_range'] = (0.8, 0.1)
        transformation_para['red_range'] = (1.9, 2.4)
        transformation_para['blue_range'] = (1.5, 1.9)
        transformation_para['quantisation'] = [12, 14, 16]

        # camera color matrix
        xyz2cams = [[[1.0234, -0.2969, -0.2266],
                     [-0.5625, 1.6328, -0.0469],
                     [-0.0703, 0.2188, 0.6406]],
                    [[0.4913, -0.0541, -0.0202],
                     [-0.613, 1.3513, 0.2906],
                     [-0.1564, 0.2151, 0.7183]],
                    [[0.838, -0.263, -0.0639],
                     [-0.2887, 1.0725, 0.2496],
                     [-0.0627, 0.1427, 0.5438]],
                    [[0.6596, -0.2079, -0.0562],
                     [-0.4782, 1.3016, 0.1933],
                     [-0.097, 0.1581, 0.5181]]]
        rgb2xyz = [[0.4124564, 0.3575761, 0.1804375],
                   [0.2126729, 0.7151522, 0.0721750],
                   [0.0193339, 0.1191920, 0.9503041]]

        img1 = img.permute(1, 2, 0)  # (C, H, W) -- (H, W, C)
        img1 = img1 / 255.0
        img1 = 0.5 - torch.sin(torch.asin(1.0 - 2.0 * img1) / 3.0)

        # inverse gamma
        epsilon = torch.FloatTensor([1e-8]).to(torch.device(device))
        gamma = random.uniform(transformation_para['gamma_range'][0], transformation_para['gamma_range'][1])
        img2 = torch.max(img1, epsilon) ** gamma

        xyz2cam = random.choice(xyz2cams)
        rgb2cam = np.matmul(xyz2cam, rgb2xyz)
        rgb2cam = torch.from_numpy(rgb2cam / np.sum(rgb2cam, axis=-1)).to(torch.float).to(torch.device(device))
        img3 = self.apply_ccm(img2, rgb2cam)

        # inverse WB
        img4 = gray_world_algorithm(img3)

        # darkness
        lower, upper = transformation_para['darkness_range'][0], transformation_para['darkness_range'][1]
        mu, sigma = 0.1, 0.08
        darkness = stats.truncnorm((lower - mu) / sigma, (upper - mu) / sigma, loc=mu, scale=sigma)
        darkness = darkness.rvs()
        img5 = img4 * darkness

        # add noise
        shot_noise, read_noise = random_noise_levels()
        var = img5 * shot_noise + read_noise  # here the read noise is independent
        var = torch.max(var, epsilon)
        noise = torch.normal(mean=0, std=torch.sqrt(var))
        img6 = img5 + noise

        img7 = add_poisson_noise(img6)

        # white balance
        img8 = img7
        # cRGB2sRGB
        cam2rgb = torch.inverse(rgb2cam)
        img9 = self.apply_ccm(img8, cam2rgb)
        # gamma correction
        img10 = torch.max(img9, epsilon) ** (1 / gamma)
        img_low = img10.permute(2, 0, 1)
        img_low = img_low * 255.0

        return img_low