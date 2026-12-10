import numpy as np
import skrobot
from skrobot.sdf import UnionSDF
from tendon import Tendon
import time


class SDFWrapWrapper:
        def __init__(self, sdf):
            self._sdf = sdf
        def worldcoords(self):
            # UnionSDF does not have parent -> coords returns the origin in the world coordinates
            # Child SDF (femur/tibia)'s worldcoords ... automatically updated by each link's assoc
            return self._sdf.copy_worldcoords()


def beta_acute(alpha):
    return 2.0 * np.arctan(((3-2*np.sqrt(2)) * np.sin(alpha)) / (1-np.cos(alpha)))

def main():
    # Parallel links as cruciate ligaments
    robot_fk_model = skrobot.models.urdf.RobotModelFromURDF(urdf_file="./urdf/two_link_fk.urdf") # Tibia
    robot_ik_model = skrobot.models.urdf.RobotModelFromURDF(urdf_file="./urdf/two_link_ik.urdf") # Femur

    viewer = skrobot.viewers.TrimeshSceneViewer(resolution=(640, 480))
    viewer.add(robot_fk_model)
    viewer.add(robot_ik_model)

    ik_tip = skrobot.model.Box(extents=(0.01, 0.01, 0.01), face_colors=(0.75, 0.75, 0.75, 0.5))
    ik_tip.translate((0, 0, 0))
    robot_ik_model.ee_link.assoc(ik_tip, relative_coords='local')
    robots = [robot_fk_model, ik_tip]
    # robots = [ik_tip]


    ## Femur link attach
    femur_link = skrobot.model.MeshLink('./urdf/femur_sdf.stl', with_sdf=True)
    femur_link.set_color([0.75, 0.75, 0.75, 0.5])
    femur_link.translate((0.0, 0.015, 0.0))
    robot_ik_model.ee_link.assoc(femur_link, relative_coords='local')
    viewer.add(femur_link)

    ## Tibia link attach
    tibia_link = skrobot.model.MeshLink('./urdf/tibia_sdf.stl', with_sdf=True)
    tibia_link.set_color([0.75, 0.75, 0.75, 0.5])
    tibia_link.translate((0.0, 0.0, 0.016))
    robot_fk_model.tibia.assoc(tibia_link, relative_coords='local')
    viewer.add(tibia_link)


    ## Tibia ligament attachment points
    attachment_tibia_side = skrobot.model.Sphere(radius=(0.005), color=(0, 1, 0, 0.0))
    attachment_tibia_side.translate((0, 0.035, 0.015))
    robot_fk_model.tibia.assoc(attachment_tibia_side, relative_coords='local')

    attachment_tibia_forward = skrobot.model.Sphere(radius=(0.005), color=(0, 1, 0, 0.0))
    attachment_tibia_forward.translate((0.01, 0.02, -0.01))
    robot_fk_model.tibia.assoc(attachment_tibia_forward, relative_coords='local')

    attachment_tibia_backward = skrobot.model.Sphere(radius=(0.005), color=(0, 1, 0, 0.5))
    attachment_tibia_backward.translate((-0.01, 0.02, -0.01))
    robot_fk_model.tibia.assoc(attachment_tibia_backward, relative_coords='local')

    attachment_tibia_list = [attachment_tibia_side, attachment_tibia_forward, attachment_tibia_backward]
    for attachment_tibia in attachment_tibia_list:
        viewer.add(attachment_tibia)


    ## Femur ligament attachment points
    attachment_femur_list = []
    circle_points = 6
    for i in range(circle_points):
        radius = 0.015
        angle_offset = np.pi/2
        angle = -i * 2 * np.pi / circle_points + angle_offset
        attachment_femur = skrobot.model.Sphere(radius=(0.005), color=(0, 1, 0, 0.0))
        attachment_femur.translate((radius * np.cos(angle), 0.035, radius * np.sin(angle)))
        robot_ik_model.ee_link.assoc(attachment_femur, relative_coords='local')
        attachment_femur_list.append(attachment_femur)

    attachment_femur_distant = skrobot.model.Sphere(radius=(0.005), color=(0, 1, 0, 0.0))
    attachment_femur_distant.translate((0.0025, 0.035, 0.04))
    robot_ik_model.ee_link.assoc(attachment_femur_distant, relative_coords='local')
    attachment_femur_list.append(attachment_femur_distant)

    for attachment_femur in attachment_femur_list:
        viewer.add(attachment_femur)


    ## Ligament via points
    # Femur side
    ligament_via_femur = skrobot.model.Box(extents=(0.01, 0.01, 0.01), face_colors=(0.0, 0.75, 0.75, 0.5))
    ligament_via_femur.translate((0.0, 0.05, 0.0))
    robot_ik_model.ee_link.assoc(ligament_via_femur, relative_coords='local')
    viewer.add(ligament_via_femur)

    # Tibia side
    ligament_via_tibia = skrobot.model.Box(extents=(0.01, 0.01, 0.01), face_colors=(0.0, 0.75, 0.75, 0.5))
    ligament_via_tibia.translate((0.0, 0.05, 0.0))
    robot_fk_model.tibia.assoc(ligament_via_tibia, relative_coords='local')
    viewer.add(ligament_via_tibia)


    #joint update
    alpha = 0.285 # for yaw test
    #alpha = np.pi * 1.0 / 4.0 # for pitch test
    beta = beta_acute(alpha)
    theta = -alpha + beta

    robot_fk_model.joint2.joint_angle(alpha - np.pi)
    robot_ik_model.joint1.joint_angle(-beta_acute(alpha))
    robot_ik_model.joint2.joint_angle(alpha - np.pi)
    robot_fk_model.joint3.joint_angle(-np.pi*0/4)


    # Get SDF of each link (MeshLink contains _sdf internally) 
    femur_sdf = femur_link._sdf
    tibia_sdf = tibia_link._sdf

    # UnionSDF
    joint_union_sdf = UnionSDF(sdf_list=[femur_sdf, tibia_sdf])
    wrap_target = SDFWrapWrapper(joint_union_sdf)

    # Ligament add
    ligament = Tendon(name='lcl', origin=attachment_femur_list[5], insertion=attachment_tibia_list[2], 
                      via=[ligament_via_femur, ligament_via_tibia], 
                      wrap=wrap_target, method='newton')
    for obj in ligament.visual_objects:
        viewer.add(obj)
    # viewer.add(ligament.line_string)

    #view axes for checking
    # for robot in robots:
    #     axis = skrobot.model.Axis(
    #         axis_radius=0.003,
    #         axis_length=0.05,
    #         pos=robot.worldpos(),
    #         rot=robot.worldrot()
    #     )
    #     viewer.add(axis)

    viewer.show()

    # Pitch test for decision of collateral ligaments
    # i_max = 100
    # n_femur = len(attachment_femur_list)
    # tibia_num = 2

    # # Header
    # header = ["i", "alpha", "beta", "theta"] + [f"T#{tibia_num}->F#{j}" for j in range(n_femur)]
    # print(",".join(header))

    # for i in range(i_max):
    #     alpha = (i_max - i) / i_max * np.pi / 4.0
    #     beta = beta_acute(alpha)
    #     theta = -alpha + beta

    #     # joint update
    #     robot_fk_model.joint2.joint_angle(alpha - np.pi)
    #     robot_ik_model.joint1.joint_angle(-beta_acute(alpha))
    #     robot_ik_model.joint2.joint_angle(alpha - np.pi)

    #     tibia_pos = attachment_tibia_list[tibia_num].worldpos()

    #     row = [i, alpha, beta, theta]

    #     for femur in attachment_femur_list:
    #         femur_pos = femur.worldpos()
    #         dist = np.linalg.norm(tibia_pos - femur_pos)
    #         row.append(dist)

    #     # print like csv
    #     print(",".join(map(str, row)))


    # Pitch test for decision of collateral ligaments
    # i_max = 100
    # n_femur = len(attachment_femur_list)
    # tibia_num = 2




    # # pitch test of ligament sdf length
    # i_max = 10
    # tibia_num = 2 #selected attachment tibia
    # femur_num = 5 #selected attachment femur

    # input("Press Enter to start")

    # # Header
    # header = ["i", "alpha", "beta", "theta", "phi"] + [f"T#{tibia_num}->F#{femur_num}"] + ["sdf_length"]
    # print(",".join(header))

    # for i in range(i_max):
    #     alpha = (i_max - i) / i_max * np.pi / 4.0
    #     beta = beta_acute(alpha)
    #     theta = -alpha + beta

    #     # joint update
    #     robot_fk_model.joint2.joint_angle(alpha - np.pi)
    #     robot_ik_model.joint1.joint_angle(-beta_acute(alpha))
    #     robot_ik_model.joint2.joint_angle(alpha - np.pi)
    #     robot_fk_model.joint3.joint_angle(0.0)

    #     #ligament.set_line_string()
    #     ligament.redraw(viewer)

    #     tibia_pos = attachment_tibia_list[tibia_num].worldpos()

    #     row = [i, alpha, beta, theta]

    #     femur = attachment_femur_list[femur_num]
    #     femur_pos = femur.worldpos()
    #     dist = np.linalg.norm(tibia_pos - femur_pos)
    #     row.append(dist)

    #     #ligament length from sdf
    #     row.append(ligament.get_length())

    #     # print like csv
    #     print(",".join(map(str, row)))
    #     time.sleep(0.1)




    # # pitch test of ligament sdf length and femur animation
    # i_max = 10
    # tibia_num = 2 #selected attachment tibia
    # femur_num = 5 #selected attachment femur

    # # Header
    # header = ["i", "alpha", "beta", "theta", "phi"] + [f"T#{tibia_num}->F#{femur_num}"] + ["sdf_length"]
    # print(",".join(header))

    # for i in range(i_max):
    #     alpha = (i_max - i) / i_max * np.pi / 4.0
    #     beta = beta_acute(alpha)
    #     theta = -alpha + beta


    #     ## Femur link attach
    #     femur_link_tmp = skrobot.model.MeshLink('./urdf/femur_sdf.stl', with_sdf=False)
    #     femur_link_tmp.set_color([0.75, 0.75, 0.75, 0.25])
    #     femur_link_tmp.newcoords(robot_ik_model.ee_link.copy_worldcoords())
    #     femur_link_tmp.translate((0.0, 0.015, 0.0))
    #     viewer.add(femur_link_tmp)



    #     # joint update
    #     robot_fk_model.joint2.joint_angle(alpha - np.pi)
    #     robot_ik_model.joint1.joint_angle(-beta_acute(alpha))
    #     robot_ik_model.joint2.joint_angle(alpha - np.pi)
    #     robot_fk_model.joint3.joint_angle(0.0)

    #     ligament.set_line_string()
    #     ligament.redraw(viewer)

    #     tibia_pos = attachment_tibia_list[tibia_num].worldpos()

    #     row = [i, alpha, beta, theta]

    #     femur = attachment_femur_list[femur_num]
    #     femur_pos = femur.worldpos()
    #     dist = np.linalg.norm(tibia_pos - femur_pos)
    #     row.append(dist)

    #     #ligament length from sdf
    #     row.append(ligament.get_length())

    #     # print like csv
    #     print(",".join(map(str, row)))



    # # yaw test of ligament sdf length and tibia animation
    # i_max = 10
    # tibia_num = 2 #selected attachment tibia
    # femur_num = 5 #selected attachment femur

    # input("Press Enter to start")

    # # Header
    # header = ["i", "alpha", "beta", "theta", "phi"] + [f"T#{tibia_num}->F#{femur_num}"] + ["sdf_length"]
    # print(",".join(header))

    # for i in range(i_max):
    #     alpha = 0.285 #(i_max - i) / i_max * np.pi / 4.0
    #     beta = beta_acute(alpha)
    #     theta = -alpha + beta


    #     ## Tibia link attach
    #     tibia_link_tmp = skrobot.model.MeshLink('./urdf/tibia_sdf.stl', with_sdf=True)
    #     tibia_link_tmp.set_color([0.75, 0.75, 0.75, 0.25])
    #     tibia_link_tmp.translate((0.0, 0.0, 0.016))
    #     tibia_link_tmp.newcoords(robot_fk_model.tibia.copy_worldcoords())
    #     viewer.add(tibia_link_tmp)

    #     # joint update
    #     robot_fk_model.joint2.joint_angle(alpha - np.pi)
    #     robot_ik_model.joint1.joint_angle(-beta_acute(alpha))
    #     robot_ik_model.joint2.joint_angle(alpha - np.pi)
    #     robot_fk_model.joint3.joint_angle(-i / i_max * np.pi / 4.0)

    #     ligament.set_line_string()
    #     ligament.redraw(viewer)

    #     tibia_pos = attachment_tibia_list[tibia_num].worldpos()

    #     row = [i, alpha, beta, theta]

    #     femur = attachment_femur_list[femur_num]
    #     femur_pos = femur.worldpos()
    #     dist = np.linalg.norm(tibia_pos - femur_pos)
    #     row.append(dist)

    #     #ligament length from sdf
    #     row.append(ligament.get_length())

    #     # print like csv
    #     print(",".join(map(str, row)))
    #     #time.sleep(1.0)


    # pitch-and-yaw test of ligament sdf length
    i_max = 10
    j_max = 10  # joint3 partitions
    tibia_num = 2  # selected attachment tibia
    femur_num = 5  # selected attachment femur

    # Header phi <- calculated joint3 value
    header = ["i", "alpha", "beta", "theta", "phi"] + [f"T#{tibia_num}->F#{femur_num}"] + ["sdf_length"]
    print(",".join(header))

    for i in range(i_max):
        r = 1.0 * i / i_max
        alpha = (1.0 - r) * np.pi / 4.0
        beta = beta_acute(alpha)
        theta = -alpha + beta

        # supplement: joint3: -pi/4 to pi/4, 10 steps
        for j in range(j_max):
            # -pi/4 to pi/4 
            if j_max > 1:
                # phi = -np.pi / 4.0 + (j / (j_max - 1)) * (np.pi / 2.0)
                phi = -np.pi / 6.0 + (j / (j_max - 1)) * (np.pi / 3.0) # -pi/6 to pi/3 ... preventing NaN
            else:
                phi = 0.0

            # joint update
            robot_fk_model.joint2.joint_angle(alpha - np.pi)
            robot_ik_model.joint1.joint_angle(-beta_acute(alpha))
            robot_ik_model.joint2.joint_angle(alpha - np.pi)
            
            # from fixed 0.0 to loop variable phi
            robot_fk_model.joint3.joint_angle(phi)
            

            # start_time = time.perf_counter()
            ligament.set_line_string()
            # ligament.redraw(viewer)
            # end_time = time.perf_counter()
            # elapsed_time = end_time - start_time
            # print(f"Elapsed time: {elapsed_time} seconds")



            tibia_pos = attachment_tibia_list[tibia_num].worldpos()

            # row (matches to header order "i", "alpha", "beta", "theta", "phi") 
            row = [i, alpha, beta, theta, phi]

            femur = attachment_femur_list[femur_num]
            femur_pos = femur.worldpos()
            dist = np.linalg.norm(tibia_pos - femur_pos)
            row.append(dist)

            # ligament length from sdf
            row.append(ligament.get_length())

            # print like csv
            print(",".join(map(str, row)))


    input("Press Enter to exit")


if __name__ == '__main__':
    main()