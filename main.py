"""
main.py
Jalankan file ini. Butuh webcam aktif.

Kontrol tangan (di depan kamera):
  - Kepal (semua jari nutup)      -> tulisan "I LOVE YOU"
  - Cuma telunjuk berdiri         -> jadi Saturnus
  - Telunjuk + tengah (V/peace)   -> awan partikel biru
  - Telapak terbuka (4-5 jari)    -> jadi simbol hati

Tekan ESC di jendela webcam, atau tutup jendela partikel, untuk keluar.
"""

import cv2
import pygame
from pygame.locals import DOUBLEBUF, OPENGL
from OpenGL.GL import (
    glEnable, glBlendFunc, glPointSize, glClear, glPushMatrix, glPopMatrix,
    glTranslatef, glRotatef,
    GL_DEPTH_TEST, GL_BLEND, GL_SRC_ALPHA, GL_ONE, GL_POINT_SMOOTH,
    GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT,
)
from OpenGL.GLU import gluPerspective

from hand_tracker import HandTracker
from particles import ParticleSystem, MODE_LOVE, MODE_HEART

CAM_INDEX = 0
CAM_WIDTH, CAM_HEIGHT = 400, 300
PARTICLE_COUNT = 4000
WINDOW_SIZE = (800, 800)


def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    if not cap.isOpened():
        print("Gagal membuka webcam. Cek CAM_INDEX di main.py.")
        return

    tracker = HandTracker()
    particles = ParticleSystem(PARTICLE_COUNT)

    pygame.init()
    pygame.display.set_mode(WINDOW_SIZE, DOUBLEBUF | OPENGL)
    pygame.display.set_caption("Hand Gesture Particle Universe")

    glEnable(GL_DEPTH_TEST)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE)  # additive blending -> efek "glow"
    glEnable(GL_POINT_SMOOTH)
    glPointSize(2.2)

    gluPerspective(50, WINDOW_SIZE[0] / WINDOW_SIZE[1], 0.1, 100.0)
    glTranslatef(0.0, 0.0, -10)  # dijauhin dari -6 -> -10 biar nggak kepotong

    rotation_angle = 0.0   # sudut yang benar-benar ditampilkan
    spin_target = 0.0      # terus nambah tiap frame buat mode selain "love"
    clock = pygame.time.Clock()
    running = True

    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)  # mirror, biar kayak cermin

            mode, annotated = tracker.process(frame)
            if mode is not None:
                particles.set_target(mode)

            particles.update()

            # Waktu mode "love" atau "heart": jangan muter terus, biar
            # bentuknya (yang pipih) kebaca jelas dari depan.
            if particles.mode in (MODE_LOVE, MODE_HEART):
                target_angle = 0.0
            else:
                spin_target += 0.3
                target_angle = spin_target

            # ease ke target lewat jalur terpendek (biar nggak muter jauh
            # muter balik pas transisi masuk/keluar mode flat)
            diff = (target_angle - rotation_angle + 180) % 360 - 180
            rotation_angle += diff * 0.08

            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            glPushMatrix()
            glRotatef(rotation_angle, 0, 1, 0)
            particles.draw()
            glPopMatrix()
            pygame.display.flip()

            cv2.imshow("Hand Tracking", annotated)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC
                running = False

            clock.tick(60)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        tracker.close()
        pygame.quit()


if __name__ == "__main__":
    main()
