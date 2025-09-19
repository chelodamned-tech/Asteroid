import pygame
from circleshape import *
from constants import *
import random

class Asteroid(CircleShape):
    def __init__(self, x, y, radius):
        super().__init__(x, y, radius)

    def split(self):
        self.kill()
        if self.radius <= ASTEROID_MIN_RADIUS:
            return
        
        base = self.velocity
        if base.length_squared() == 0:
            base = pygame.Vector2(1, 0) * 60

        
        angle = random.uniform(20, 50)
        v1 = base.rotate(+angle) * 1.2
        v2 = base.rotate(-angle) * 1.2

     
        new_r = self.radius - ASTEROID_MIN_RADIUS

       
        a1 = Asteroid(self.position.x, self.position.y, new_r)
        a2 = Asteroid(self.position.x, self.position.y, new_r)
        a1.velocity = v1
        a2.velocity = v2
                

    def draw(self, screen):
        pygame.draw.circle(screen, pygame.Color("white"), (self.position.x, self.position.y), self.radius, 2)

    def update(self, dt):
        self.position += self.velocity * dt