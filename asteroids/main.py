import pygame
from constants import *
from circleshape import *
from player import Player
from asteroid import Asteroid
from asteroidfield import AsteroidField
from shot import Shot

def main():
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    
    clock = pygame.time.Clock()
    dt = 0
    
    

    updatable = pygame.sprite.Group()
    drawable = pygame.sprite.Group()
    asteroids= pygame.sprite.Group()
    shots = pygame.sprite.Group()
      
    Player.containers = (updatable, drawable)
    Asteroid.containers = (asteroids, updatable, drawable)
    AsteroidField.containers = updatable
    Shot.containers = (shots, updatable, drawable)

    player = Player(int(SCREEN_WIDTH/2), int(SCREEN_HEIGHT/2))

    asteroid_field = AsteroidField()

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
        screen.fill((0, 0, 0))

        updatable.update(dt)

        for a in list(asteroids):
            if player.collision(a):
                print("Game Over!")
                raise SystemExit

        for a in list(asteroids):
            for b in list(shots):
                if a.collision(b):
                    a.split()   # <-- split (small ones just vanish)
                    b.kill()
                    break
            
        for asteroid in list(asteroids):    
            for bullet in list(shots):
                if asteroid.collision(bullet):
                    asteroid.kill()          
                    bullet.kill()           
                    break 

        for sprite in drawable:
            sprite.draw(screen)
      

        pygame.display.flip()

        dt = clock.tick(60)/1000
        


if __name__ == "__main__":
    main()
