// Perspective CPU rasterizer: OpenCV camera x right, y down, z forward.
// Real camera K; reciprocal-depth z buffer and perspective-correct normals.
// No camera fitting, geometry normalization, scene-depth masking or pose edits.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
namespace {
struct V3 { float x,y,z; };
struct P3 { double x,y,iz; bool ok; };
V3 norm(V3 v) { float d=std::sqrt(v.x*v.x+v.y*v.y+v.z*v.z); return d>1e-12f?V3{v.x/d,v.y/d,v.z/d}:V3{0,0,-1}; }
float dot(V3 a,V3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
std::array<unsigned char,3> shade(V3 n) {
 n=norm(n);if(n.z>0){n.x=-n.x;n.y=-n.y;n.z=-n.z;}
 static V3 key=norm({-.35f,-.55f,-1.f}),fill=norm({.7f,.15f,-.5f});
 float lit=.38f+.48f*std::max(0.f,dot(n,key))+.15f*std::max(0.f,dot(n,fill));
 float spec=.08f*std::pow(std::max(0.f,-n.z),25.f);
 auto c=[&](float a){return (unsigned char)std::lround(255.f*std::pow(std::clamp(a,0.f,1.f),1.f/2.2f));};
 return {c(.90f*lit+spec),c(.91f*lit+spec),c(.93f*lit+spec)};
}
}
extern "C" void render_overlay_mesh(const float* vertices,const float* normals,int N,const int* faces,int F,int width,int height,const float* K,unsigned char* rgb,std::uint8_t* mask) {
 if(width<=0||height<=0||!rgb||!mask)return;
 std::size_t count=(std::size_t)width*height;std::fill(rgb,rgb+3*count,0);std::fill(mask,mask+count,0);
 if(!vertices||!normals||!faces||!K||N<=0||F<=0)return;
 std::vector<P3> p(N);for(int i=0;i<N;i++) {const float* v=vertices+3*(std::size_t)i;double z=K[6]*v[0]+K[7]*v[1]+K[8]*v[2];bool ok=std::isfinite(z)&&z>1e-4;p[i]={(K[0]*v[0]+K[1]*v[1]+K[2]*v[2])/z,(K[3]*v[0]+K[4]*v[1]+K[5]*v[2])/z,1./z,ok};}
 std::vector<float> izbuf(count,0.f);
 for(int j=0;j<F;j++) {
  const int* f=faces+3*(std::size_t)j;if(f[0]<0||f[1]<0||f[2]<0||f[0]>=N||f[1]>=N||f[2]>=N)continue;
  P3 a=p[f[0]],b=p[f[1]],c=p[f[2]];if(!a.ok||!b.ok||!c.ok)continue;
  double den=(b.y-c.y)*(a.x-c.x)+(c.x-b.x)*(a.y-c.y);if(!std::isfinite(den)||std::abs(den)<1e-12)continue;
  double minx=std::min({a.x,b.x,c.x}),maxx=std::max({a.x,b.x,c.x}),miny=std::min({a.y,b.y,c.y}),maxy=std::max({a.y,b.y,c.y});
  if(maxx<.5||maxy<.5||minx>width-.5||miny>height-.5)continue;
  int x0=(int)std::clamp(std::ceil(minx-.5),0.,width-1.),x1=(int)std::clamp(std::floor(maxx-.5),0.,width-1.);
  int y0=(int)std::clamp(std::ceil(miny-.5),0.,height-1.),y1=(int)std::clamp(std::floor(maxy-.5),0.,height-1.);if(x1<x0||y1<y0)continue;
  const float* na=normals+3*(std::size_t)f[0];const float* nb=normals+3*(std::size_t)f[1];const float* nc=normals+3*(std::size_t)f[2];
  double wa_dx=(b.y-c.y)/den,wa_dy=(c.x-b.x)/den,wb_dx=(c.y-a.y)/den,wb_dy=(a.x-c.x)/den;
  double wa0=((b.y-c.y)*(x0+.5-c.x)+(c.x-b.x)*(y0+.5-c.y))/den,wb0=((c.y-a.y)*(x0+.5-c.x)+(a.x-c.x)*(y0+.5-c.y))/den;
  for(int y=y0;y<=y1;y++,wa0+=wa_dy,wb0+=wb_dy){double wa=wa0,wb=wb0;std::size_t o=(std::size_t)y*width+x0;
   for(int x=x0;x<=x1;x++,o++,wa+=wa_dx,wb+=wb_dx){double wc=1-wa-wb;if(wa<-1e-9||wb<-1e-9||wc<-1e-9)continue;
    double iz=wa*a.iz+wb*b.iz+wc*c.iz;if(!std::isfinite(iz)||iz<=izbuf[o])continue;
    double aa=wa*a.iz/iz,bb=wb*b.iz/iz,cc=wc*c.iz/iz;
    auto color=shade({(float)(aa*na[0]+bb*nb[0]+cc*nc[0]),(float)(aa*na[1]+bb*nb[1]+cc*nc[1]),(float)(aa*na[2]+bb*nb[2]+cc*nc[2])});
    rgb[3*o]=color[0];rgb[3*o+1]=color[1];rgb[3*o+2]=color[2];mask[o]=255;izbuf[o]=(float)iz;
   }
  }
 }
}

