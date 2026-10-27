// Deterministic CPU orthographic white-clay rasterizer for diagnostic media.
// Coordinate convention: camera x right, y up, and larger z closer to viewer.
// No geometry normalization, alignment, culling, or pose changes are performed.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
struct V3 { float x, y, z; };
struct P3 { double x, y; float z; bool finite; };

V3 normalize(V3 v) {
    const float n2 = v.x*v.x + v.y*v.y + v.z*v.z;
    if (!std::isfinite(n2) || n2 < 1e-20f) return {0.f, 0.f, 1.f};
    const float inv = 1.f/std::sqrt(n2);
    return {v.x*inv, v.y*inv, v.z*inv};
}

float dot(V3 a, V3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }

float power35(float a) {
    const float a2=a*a, a4=a2*a2, a8=a4*a4, a16=a8*a8, a32=a16*a16;
    return a32*a2*a;
}

const std::array<unsigned char,4097>& gamma_table() {
    static const std::array<unsigned char,4097> table=[] {
        std::array<unsigned char,4097> out{};
        for (std::size_t i=0;i<out.size();++i)
            out[i]=static_cast<unsigned char>(std::lround(255.*std::pow(i/4096.,1./2.2)));
        return out;
    }();
    return table;
}

unsigned char channel(float value) {
    const float clamped=std::max(0.f,std::min(1.f,value));
    const auto index=static_cast<std::size_t>(std::lround(clamped*4096.f));
    return gamma_table()[index];
}

std::array<unsigned char,3> shade(V3 n) {
    static const V3 key=normalize({-.35f,.65f,1.f});
    static const V3 fill=normalize({.75f,.15f,.55f});
    static const V3 half_key=normalize({key.x,key.y,key.z+1.f});
    n=normalize(n);
    const float light=.43f+.46f*std::max(0.f,dot(n,key))+.13f*std::max(0.f,dot(n,fill));
    const float spec=.12f*power35(std::max(0.f,dot(n,half_key)));
    return {channel(.88f*light+spec),channel(.89f*light+spec),channel(.91f*light+spec)};
}
}  // namespace

extern "C" void render_mesh(
    const float* vertices, const float* vertex_normals, int N,
    const int* faces, int F, int width, int height,
    float center_x, float center_y, float ymag,
    unsigned char* rgb_out, std::uint8_t* mask_out) {
    if (width<=0 || height<=0 || !rgb_out || !mask_out) return;
    const std::size_t count=static_cast<std::size_t>(width)*static_cast<std::size_t>(height);
    for (std::size_t p=0;p<count;++p) {
        rgb_out[3*p]=244;rgb_out[3*p+1]=246;rgb_out[3*p+2]=248;mask_out[p]=0;
    }
    if (!vertices || !faces || N<=0 || F<=0 || !std::isfinite(ymag) || ymag<=0.f ||
        !std::isfinite(center_x) || !std::isfinite(center_y)) return;
    const double scale=static_cast<double>(height)/(2.*ymag);
    std::vector<P3> projected(static_cast<std::size_t>(N));
    for (int i=0;i<N;++i) {
        const float* v=vertices+3*static_cast<std::size_t>(i);
        projected[i]={(v[0]-static_cast<double>(center_x))*scale+.5*width,
                      .5*height-(v[1]-static_cast<double>(center_y))*scale,
                      v[2],std::isfinite(v[0])&&std::isfinite(v[1])&&std::isfinite(v[2])};
    }
    std::vector<float> depth(count,-std::numeric_limits<float>::infinity());
    for (int f=0;f<F;++f) {
        const int* ids=faces+3*static_cast<std::size_t>(f);
        if (ids[0]<0 || ids[1]<0 || ids[2]<0 || ids[0]>=N || ids[1]>=N || ids[2]>=N) continue;
        const P3 &a=projected[ids[0]],&b=projected[ids[1]],&c=projected[ids[2]];
        if (!a.finite || !b.finite || !c.finite) continue;
        const double denom=(b.y-c.y)*(a.x-c.x)+(c.x-b.x)*(a.y-c.y);
        if (!std::isfinite(denom) || std::abs(denom)<1e-12) continue;
        const double min_x=std::min({a.x,b.x,c.x}),max_x=std::max({a.x,b.x,c.x});
        const double min_y=std::min({a.y,b.y,c.y}),max_y=std::max({a.y,b.y,c.y});
        if (max_x<.5 || max_y<.5 || min_x>width-.5 || min_y>height-.5) continue;
        // Clamp floating bounds before conversion so even enormous off-screen triangles are safe.
        const int x0=static_cast<int>(std::max(0.,std::min(width-1.,std::ceil(min_x-.5))));
        const int x1=static_cast<int>(std::max(0.,std::min(width-1.,std::floor(max_x-.5))));
        const int y0=static_cast<int>(std::max(0.,std::min(height-1.,std::ceil(min_y-.5))));
        const int y1=static_cast<int>(std::max(0.,std::min(height-1.,std::floor(max_y-.5))));
        if (x1<x0 || y1<y0) continue;
        V3 na{},nb{},nc{};
        if (vertex_normals) {
            const float* p=vertex_normals+3*static_cast<std::size_t>(ids[0]);na={p[0],p[1],p[2]};
            p=vertex_normals+3*static_cast<std::size_t>(ids[1]);nb={p[0],p[1],p[2]};
            p=vertex_normals+3*static_cast<std::size_t>(ids[2]);nc={p[0],p[1],p[2]};
        } else {
            const float* va=vertices+3*static_cast<std::size_t>(ids[0]);
            const float* vb=vertices+3*static_cast<std::size_t>(ids[1]);
            const float* vc=vertices+3*static_cast<std::size_t>(ids[2]);
            const V3 u={vb[0]-va[0],vb[1]-va[1],vb[2]-va[2]},v={vc[0]-va[0],vc[1]-va[1],vc[2]-va[2]};
            na=nb=nc=normalize({u.y*v.z-u.z*v.y,u.z*v.x-u.x*v.z,u.x*v.y-u.y*v.x});
        }
        const double inv=1./denom;
        const double wa_dx=(b.y-c.y)*inv,wa_dy=(c.x-b.x)*inv;
        const double wb_dx=(c.y-a.y)*inv,wb_dy=(a.x-c.x)*inv;
        const double px=x0+.5,py=y0+.5;
        double wa_row=((b.y-c.y)*(px-c.x)+(c.x-b.x)*(py-c.y))*inv;
        double wb_row=((c.y-a.y)*(px-c.x)+(a.x-c.x)*(py-c.y))*inv;
        for (int y=y0;y<=y1;++y,wa_row+=wa_dy,wb_row+=wb_dy) {
            double wa=wa_row,wb=wb_row;
            std::size_t p=static_cast<std::size_t>(y)*width+x0;
            for (int x=x0;x<=x1;++x,++p,wa+=wa_dx,wb+=wb_dx) {
                const double wc=1.-wa-wb;
                if (wa<-1e-9 || wb<-1e-9 || wc<-1e-9) continue;
                const float z=static_cast<float>(wa*a.z+wb*b.z+wc*c.z);
                if (!std::isfinite(z) || z<=depth[p]) continue;
                const V3 normal={static_cast<float>(wa*na.x+wb*nb.x+wc*nc.x),
                                 static_cast<float>(wa*na.y+wb*nb.y+wc*nc.y),
                                 static_cast<float>(wa*na.z+wb*nb.z+wc*nc.z)};
                const auto color=shade(normal);
                rgb_out[3*p]=color[0];rgb_out[3*p+1]=color[1];rgb_out[3*p+2]=color[2];
                depth[p]=z;mask_out[p]=255;
            }
        }
    }
}
