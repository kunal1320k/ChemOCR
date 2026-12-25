#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define ORT_API_MANUAL_INIT
#include <winsock2.h>
#include <windows.h>
#include <wincodec.h>
#include <wincrypt.h>
#ifndef _MSC_VER
#undef _stdcall
#define _stdcall __stdcall
#endif
#include <onnxruntime_cxx_api.h>
#include <httplib.h>
#include <json.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

template<class T> struct Com {
    T* p = nullptr;
    ~Com() { if (p) p->Release(); }
    T** out() { return &p; }
    T* operator->() const { return p; }
    Com() = default;
    Com(const Com&) = delete;
    Com& operator=(const Com&) = delete;
};
struct Apartment {
    HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    ~Apartment() { if (SUCCEEDED(hr)) CoUninitialize(); }
};
void check(HRESULT hr) {
    if (FAILED(hr)) throw std::runtime_error("Windows image decoder could not read this image.");
}
struct Image {
    int w, h;
    std::vector<uint8_t> rgb;
};
Image decode(const std::string& bytes) {
    if (bytes.empty() || bytes.size() > 10 * 1024 * 1024)
        throw std::runtime_error("Image must be between 1 byte and 10 MB.");
    Apartment apartment;
    Com<IWICImagingFactory> factory;
    check(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
        IID_IWICImagingFactory, reinterpret_cast<void**>(factory.out())));
    Com<IWICStream> stream;
    check(factory->CreateStream(stream.out()));
    check(stream->InitializeFromMemory(reinterpret_cast<BYTE*>(const_cast<char*>(bytes.data())),
        static_cast<DWORD>(bytes.size())));
    Com<IWICBitmapDecoder> decoder;
    check(factory->CreateDecoderFromStream(stream.p, nullptr, WICDecodeMetadataCacheOnLoad, decoder.out()));
    Com<IWICBitmapFrameDecode> frame;
    check(decoder->GetFrame(0, frame.out()));
    UINT w = 0, h = 0;
    check(frame->GetSize(&w, &h));
    if (!w || !h || uint64_t(w)*h > 40000000 || w > 20000 || h > 20000)
        throw std::runtime_error("Image dimensions are too large.");
    Com<IWICFormatConverter> converter;
    check(factory->CreateFormatConverter(converter.out()));
    check(converter->Initialize(frame.p, GUID_WICPixelFormat24bppRGB,
        WICBitmapDitherTypeNone, nullptr, 0, WICBitmapPaletteTypeCustom));
    Image im{int(w), int(h), std::vector<uint8_t>(size_t(w)*h*3)};
    check(converter->CopyPixels(nullptr, w*3, static_cast<UINT>(im.rgb.size()), im.rgb.data()));
    return im;
}
uint8_t clamp_byte(double x) { return uint8_t(std::clamp(std::lround(x), 0L, 255L)); }
void clean_background(Image& im) {
    const int w=im.w, h=im.h;
    std::vector<uint8_t> gray(size_t(w)*h), blur(gray.size());
    for (size_t i=0; i<gray.size(); ++i)
        gray[i]=clamp_byte(.299*im.rgb[i*3]+.587*im.rgb[i*3+1]+.114*im.rgb[i*3+2]);
    auto reflect=[](int x,int n) { if(n<=1)return 0; if(x<0)return -x; if(x>=n)return 2*n-2-x; return x; };
    const int k[3]={1,2,1};
    std::array<uint64_t,256> hist{};
    uint64_t sum=0;
    for(int y=0;y<h;++y) for(int x=0;x<w;++x) {
        int v=0;
        for(int j=-1;j<=1;++j) for(int i=-1;i<=1;++i)
            v+=k[j+1]*k[i+1]*gray[size_t(reflect(y+j,h))*w+reflect(x+i,w)];
        int b=(v+8)/16; blur[size_t(y)*w+x]=uint8_t(b); ++hist[b]; sum+=b;
    }
    double best=-1; int threshold=0; uint64_t count=0, partial=0;
    for(int t=0;t<256;++t) {
        count+=hist[t]; partial+=hist[t]*t;
        if(!count || count==gray.size()) continue;
        double a=double(partial)/count, b=double(sum-partial)/(gray.size()-count);
        double score=double(count)*double(gray.size()-count)*(a-b)*(a-b);
        if(score>best) {best=score;threshold=t;}
    }
    size_t white=0;
    for(auto b:blur) if(b>threshold) ++white;
    bool invert=white < blur.size()/2;
    for(size_t i=0;i<blur.size();++i) {
        uint8_t b=((blur[i]>threshold)^invert)?255:0;
        im.rgb[i*3]=im.rgb[i*3+1]=im.rgb[i*3+2]=b;
    }
}
std::vector<float> preprocess(const Image& im) {
    constexpr int N=384;
    constexpr float mean[3]={.485f,.456f,.406f}, sd[3]={.229f,.224f,.225f};
    std::vector<float> out(3*N*N);
    for(int y=0;y<N;++y) for(int x=0;x<N;++x) {
        double sx=std::clamp((x+.5)*im.w/N-.5,0.,double(im.w-1));
        double sy=std::clamp((y+.5)*im.h/N-.5,0.,double(im.h-1));
        int x0=int(sx), y0=int(sy), x1=std::min(x0+1,im.w-1), y1=std::min(y0+1,im.h-1);
        double dx=sx-x0, dy=sy-y0;
        for(int c=0;c<3;++c) {
            auto at=[&](int xx,int yy){return im.rgb[(size_t(yy)*im.w+xx)*3+c];};
            uint8_t b=clamp_byte((1-dy)*((1-dx)*at(x0,y0)+dx*at(x1,y0))+
                            dy*((1-dx)*at(x0,y1)+dx*at(x1,y1)));
            out[c*N*N+y*N+x]=(b/255.f-mean[c])/sd[c];
        }
    }
    return out;
}
std::string read_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if(!f) throw std::runtime_error("Missing file: "+p.string());
    return std::string(std::istreambuf_iterator<char>(f), {});
}
struct Box { int x,y,w,h; };
std::vector<Box> find_parts(const Image& source) {
    // Locate connected ink regions on a bounded-size thumbnail.
    double scale=std::min(1.,1024./std::max(source.w,source.h));
    int w=std::max(1,int(std::lround(source.w*scale)));
    int h=std::max(1,int(std::lround(source.h*scale)));
    Image thumb{w,h,std::vector<uint8_t>(size_t(w)*h*3)};
    for(int y=0;y<h;++y) for(int x=0;x<w;++x) for(int c=0;c<3;++c)
        thumb.rgb[(size_t(y)*w+x)*3+c]=source.rgb[(size_t(std::min(source.h-1,int(y/scale)))*source.w+
            std::min(source.w-1,int(x/scale)))*3+c];
    clean_background(thumb);
    std::vector<int> integral(size_t(w+1)*(h+1),0);
    for(int y=0;y<h;++y) {
        int row=0;
        for(int x=0;x<w;++x) {
            row+=thumb.rgb[(size_t(y)*w+x)*3]<128;
            integral[size_t(y+1)*(w+1)+x+1]=integral[size_t(y)*(w+1)+x+1]+row;
        }
    }
    std::vector<uint8_t> mask(size_t(w)*h);
    for(int y=0;y<h;++y) for(int x=0;x<w;++x) {
        int l=std::max(0,x-4),r=std::min(w,x+5),t=std::max(0,y-4),b=std::min(h,y+5);
        int n=integral[size_t(b)*(w+1)+r]-integral[size_t(t)*(w+1)+r]
             -integral[size_t(b)*(w+1)+l]+integral[size_t(t)*(w+1)+l];
        mask[size_t(y)*w+x]=n>0;
    }
    std::vector<Box> boxes;
    std::vector<int> queue;
    for(int y=0;y<h;++y) for(int x=0;x<w;++x) {
        int first=y*w+x;
        if(!mask[first]) continue;
        mask[first]=0; queue.clear(); queue.push_back(first);
        int l=x,r=x,t=y,b=y;
        for(size_t q=0;q<queue.size();++q) {
            int at=queue[q], xx=at%w, yy=at/w;
            l=std::min(l,xx);r=std::max(r,xx);t=std::min(t,yy);b=std::max(b,yy);
            for(auto [dx,dy]:std::array<std::pair<int,int>,4>{{{1,0},{-1,0},{0,1},{0,-1}}}) {
                int nx=xx+dx,ny=yy+dy;
                if(nx>=0 && nx<w && ny>=0 && ny<h && mask[size_t(ny)*w+nx]) {
                    mask[size_t(ny)*w+nx]=0;queue.push_back(ny*w+nx);
                }
            }
        }
        int bw=r-l+1,bh=b-t+1;
        if(bw<24 || bh<24 || double(bw)*bh/(w*h)<.002) continue;
        int x0=std::max(0,int(std::floor((l-12)/scale))),y0=std::max(0,int(std::floor((t-12)/scale)));
        int x1=std::min(source.w,int(std::ceil((r+13)/scale))),y1=std::min(source.h,int(std::ceil((b+13)/scale)));
        boxes.push_back({x0,y0,x1-x0,y1-y0});
    }
    std::sort(boxes.begin(),boxes.end(),[&](const Box& a,const Box& b) {
        int band=std::max(24,source.h/12);
        return std::pair{a.y/band,a.x}<std::pair{b.y/band,b.x};
    });
    if(boxes.size()>8) boxes.resize(8);
    return boxes;
}
Image crop_image(const Image& image,Box b) {
    Image out{b.w,b.h,std::vector<uint8_t>(size_t(b.w)*b.h*3)};
    for(int y=0;y<b.h;++y)
        std::copy_n(image.rgb.data()+(size_t(y+b.y)*image.w+b.x)*3,b.w*3,
                    out.rgb.data()+size_t(y)*b.w*3);
    return out;
}
struct Engine {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING,"MolParser"};
    Ort::SessionOptions opts;
    Ort::Session encoder{nullptr}, decoder{nullptr};
    Ort::MemoryInfo memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    std::vector<std::string> vocab;
    std::mutex inference_mutex;
    Engine(const fs::path& root) {
        opts.SetIntraOpNumThreads(4);
        opts.SetInterOpNumThreads(1);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        encoder=Ort::Session(env,(root/L"encoder.onnx").c_str(),opts);
        decoder=Ort::Session(env,(root/L"decoder.onnx").c_str(),opts);
        vocab=json::parse(read_file(root/L"vocab.json")).get<std::vector<std::string>>();
        if(vocab.size()!=414) throw std::runtime_error("Unexpected vocabulary size.");
    }
    json predict_image(Image im,bool clean) {
        std::lock_guard<std::mutex> lock(inference_mutex);
        auto start=Clock::now();
        auto [lo,hi]=std::minmax_element(im.rgb.begin(),im.rgb.end());
        if(lo!=im.rgb.end() && int(*hi)-int(*lo)<8)
            throw std::runtime_error("Image appears blank or has too little contrast. Edit it and retry.");
        if(clean) clean_background(im);
        auto pixels=preprocess(im);
        std::array<int64_t,4> pshape{1,3,384,384};
        auto input=Ort::Value::CreateTensor<float>(memory,pixels.data(),pixels.size(),pshape.data(),pshape.size());
        const char* en_in[]={"pixels"}; const char* en_out[]={"cross"};
        auto encoded=encoder.Run(Ort::RunOptions{nullptr},en_in,&input,1,en_out,1);
        std::vector<float> initial(1);
        std::array<int64_t,6> empty_shape{6,2,1,4,0,48};
        auto past=Ort::Value::CreateTensor<float>(memory,initial.data(),0,empty_shape.data(),empty_shape.size());
        int64_t token=0, position=0;
        std::array<int64_t,2> scalar_shape{1,1};
        const char* names[]={"token","position","past","cross"};
        const char* outputs[]={"logits","present"};
        std::string raw;
        double confidence=0; int count=0; bool ended=false;
        for(position=0;position<384;++position) {
            auto tok=Ort::Value::CreateTensor<int64_t>(memory,&token,1,scalar_shape.data(),2);
            auto pos=Ort::Value::CreateTensor<int64_t>(memory,&position,1,scalar_shape.data(),2);
            // Non-owning input views keep the encoder output and previous cache alive.
            std::array<Ort::Value,4> values{std::move(tok),std::move(pos),std::move(past),Ort::Value{nullptr}};
            auto cross_shape=encoded[0].GetTensorTypeAndShapeInfo().GetShape();
            values[3]=Ort::Value::CreateTensor<float>(memory,encoded[0].GetTensorMutableData<float>(),
                encoded[0].GetTensorTypeAndShapeInfo().GetElementCount(),cross_shape.data(),cross_shape.size());
            auto result=decoder.Run(Ort::RunOptions{nullptr},names,values.data(),4,outputs,2);
            const float* logits=result[0].GetTensorData<float>();
            int best=int(std::max_element(logits,logits+vocab.size())-logits);
            // Transformers forces EOS on the last generation step.
            if(position==383) best=2;
            double denom=0;
            for(size_t i=0;i<vocab.size();++i) denom+=std::exp(double(logits[i]-logits[best]));
            if(best!=1 && best!=2) {confidence+=1./denom; ++count;}
            past=std::move(result[1]); token=best;
            if(best==2) {ended=true;break;}
            if(best!=0 && best!=1 && best!=3) raw+=vocab[best];
        }
        auto sep=raw.find("<sep>");
        std::string smiles=raw.substr(0,sep);
        std::string extension=sep==std::string::npos?"":raw.substr(sep+5);
        double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        return {{"smiles",smiles},{"raw_output",raw},{"extension",extension},
            {"confidence",count?json(confidence/count):json(nullptr)},{"valid",false},
            {"validation","unavailable"},{"complete",ended},{"device","cpu"},
            {"timings",{{"total_ms",ms}}}};
    }
    json predict(const std::string& bytes,bool clean,bool split=false) {
        Image im=decode(bytes);
        if(split) {
            auto boxes=find_parts(im);
            if(boxes.size()>1) {
                json results=json::array(), bounds=json::array();
                for(auto b:boxes) {
                    results.push_back(predict_image(crop_image(im,b),clean));
                    bounds.push_back({{"x",b.x},{"y",b.y},{"w",b.w},{"h",b.h}});
                }
                json response=results[0];
                response["results"]=results;response["boxes"]=bounds;response["count"]=results.size();
                return response;
            }
        }
        return predict_image(std::move(im),clean);
    }
};

std::string unbase64(const std::string& text) {
    DWORD n=0;
    if(!CryptStringToBinaryA(text.c_str(),static_cast<DWORD>(text.size()),CRYPT_STRING_BASE64,nullptr,&n,nullptr,nullptr))
        throw std::runtime_error("Invalid chemistry response.");
    std::string out(n,'\0');
    if(!CryptStringToBinaryA(text.c_str(),static_cast<DWORD>(text.size()),CRYPT_STRING_BASE64,
            reinterpret_cast<BYTE*>(out.data()),&n,nullptr,nullptr))
        throw std::runtime_error("Invalid chemistry response.");
    out.resize(n);return out;
}
struct Chemistry {
    HANDLE input=nullptr, output=nullptr, process=nullptr;
    std::mutex mutex;
    std::string pending;
    json health;
    bool ready=false;
    Chemistry(const fs::path& root) {
        auto exe=root/L"chem-runtime"/L"python.exe", script=root/L"chemistry"/L"worker.py";
        if(!fs::exists(exe) || !fs::exists(script)) return;
        SECURITY_ATTRIBUTES sa{sizeof(sa),nullptr,TRUE};
        HANDLE child_in=nullptr, child_out=nullptr;
        HANDLE null_file=INVALID_HANDLE_VALUE;
        if(!CreatePipe(&child_in,&input,&sa,0) || !CreatePipe(&output,&child_out,&sa,0)) {
            if(child_in) CloseHandle(child_in);
            if(child_out) CloseHandle(child_out);
            return;
        }
        SetHandleInformation(input,HANDLE_FLAG_INHERIT,0);
        SetHandleInformation(output,HANDLE_FLAG_INHERIT,0);
        null_file=CreateFileW(L"NUL",GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE,&sa,OPEN_EXISTING,0,nullptr);
        STARTUPINFOW si{};si.cb=sizeof(si);si.dwFlags=STARTF_USESTDHANDLES;
        si.hStdInput=child_in;si.hStdOutput=child_out;si.hStdError=null_file;
        PROCESS_INFORMATION pi{};
        std::wstring command=L"\""+exe.wstring()+L"\" -B -u \""+script.wstring()+L"\"";
        bool ok=CreateProcessW(exe.c_str(),command.data(),nullptr,nullptr,TRUE,CREATE_NO_WINDOW,
            nullptr,root.c_str(),&si,&pi);
        CloseHandle(child_in);CloseHandle(child_out);
        if(null_file!=INVALID_HANDLE_VALUE) CloseHandle(null_file);
        if(!ok) return;
        CloseHandle(pi.hThread);process=pi.hProcess;
        try {health=call({{"op","health"}});ready=true;}
        catch(const std::exception& e) {std::cerr<<"Chemistry unavailable: "<<e.what()<<"\n";}
    }
    ~Chemistry() {
        if(input) CloseHandle(input);
        if(process) {
            if(WaitForSingleObject(process,2000)==WAIT_TIMEOUT) TerminateProcess(process,1);
            CloseHandle(process);
        }
        if(output) CloseHandle(output);
    }
    json call(const json& request) {
        std::lock_guard<std::mutex> lock(mutex);
        if(!process || !input || !output) throw std::runtime_error("Chemistry component is unavailable.");
        std::string line=request.dump()+"\n";
        size_t sent=0;
        while(sent<line.size()) {
            DWORD n=0;
            if(!WriteFile(input,line.data()+sent,static_cast<DWORD>(line.size()-sent),&n,nullptr) || !n)
                throw std::runtime_error("Chemistry component stopped.");
            sent+=n;
        }
        while(pending.find('\n')==std::string::npos) {
            char buf[8192];DWORD n=0;
            if(!ReadFile(output,buf,sizeof(buf),&n,nullptr) || !n)
                throw std::runtime_error("Chemistry component stopped.");
            pending.append(buf,n);
            if(pending.size()>32*1024*1024) throw std::runtime_error("Chemistry response is too large.");
        }
        size_t end=pending.find('\n');
        json response=json::parse(pending.substr(0,end));
        pending.erase(0,end+1);
        if(!response.value("ok",false)) throw std::runtime_error(response.value("error",std::string("Chemistry failed.")));
        return response.at("result");
    }
    void enrich(json& result) {
        if(!ready) return;
        if(result.contains("results") && result["results"].is_array()) {
            for(auto& part:result["results"]) enrich(part);
            if(!result["results"].empty()) {
                json first=result["results"][0];
                result.update(first);
            }
            return;
        }
        try {
            auto data=call({{"op","enrich"},{"smiles",result.value("smiles",std::string())},
                            {"confidence",result["confidence"]}});
            result.update(data);
            result.erase("validation");
        } catch(const std::exception& e) {
            result["validation"]="unavailable";result["chemistry_error"]=e.what();
        }
    }
};
std::wstring wide(const std::string& s) {
    if(s.empty()) return {};
    int n=MultiByteToWideChar(CP_UTF8,0,s.data(),static_cast<int>(s.size()),nullptr,0);
    std::wstring out(n,L'\0');
    MultiByteToWideChar(CP_UTF8,0,s.data(),static_cast<int>(s.size()),out.data(),n);
    return out;
}
std::mutex clipboard_mutex;
template<class Fn>
void with_windows_clipboard(Fn&& fill) {
    std::lock_guard<std::mutex> lock(clipboard_mutex);
    HWND owner=CreateWindowExW(0,L"STATIC",L"MolParser",WS_POPUP,0,0,0,0,nullptr,nullptr,GetModuleHandleW(nullptr),nullptr);
    bool opened=false;
    for(int i=0;i<20 && !opened;++i) {opened=OpenClipboard(owner);if(!opened) Sleep(50);}
    if(!opened) {if(owner)DestroyWindow(owner);throw std::runtime_error("Clipboard is busy.");}
    auto put=[](UINT format,const void* data,size_t size) {
        if(!format) return false;
        HGLOBAL h=GlobalAlloc(GMEM_MOVEABLE,size);
        if(!h) return false;
        void* p=GlobalLock(h);
        if(!p) {GlobalFree(h);return false;}
        std::memcpy(p,data,size);GlobalUnlock(h);
        if(!SetClipboardData(format,h)) {GlobalFree(h);return false;}
        return true;
    };
    EmptyClipboard();
    bool ok=fill(put);
    CloseClipboard();if(owner)DestroyWindow(owner);
    if(!ok) throw std::runtime_error("Could not write to the clipboard.");
}
void set_clipboard_text(const std::string& text) {
    std::wstring w=wide(text);w.push_back(L'\0');
    with_windows_clipboard([&](auto& put) {
        return put(CF_UNICODETEXT,w.data(),w.size()*sizeof(wchar_t));
    });
}
void set_clipboard(const json& payload) {
    std::wstring mol=wide(payload.at("molfile").get<std::string>());
    mol.push_back(L'\0');
    std::string molbytes=payload.at("molfile").get<std::string>();molbytes.push_back('\0');
    std::string cdx=payload.contains("cdx")?unbase64(payload["cdx"].get<std::string>()):std::string();
    with_windows_clipboard([&](auto& put) {
        bool ok=put(CF_UNICODETEXT,mol.data(),mol.size()*sizeof(wchar_t));
        if(!cdx.empty()) {
            put(RegisterClipboardFormatW(L"ChemDraw Interchange Format"),cdx.data(),cdx.size());
            put(RegisterClipboardFormatW(L"MDL Molfile"),molbytes.data(),molbytes.size());
        }
        return ok;
    });
}
int main(int argc,char** argv) {
    try {
        wchar_t exe[MAX_PATH]; GetModuleFileNameW(nullptr,exe,MAX_PATH);
        fs::path root=fs::path(exe).parent_path();
        HMODULE dll=LoadLibraryW((root/L"onnxruntime.dll").c_str());
        if(!dll) throw std::runtime_error("onnxruntime.dll could not be loaded.");
        auto get_api=reinterpret_cast<const OrtApiBase* (ORT_API_CALL*)()>(GetProcAddress(dll,"OrtGetApiBase"));
        if(!get_api || !get_api()->GetApi(ORT_API_VERSION)) throw std::runtime_error("Incompatible ONNX Runtime.");
        Ort::InitApi(get_api()->GetApi(ORT_API_VERSION));
        Engine engine(root/L"models");
        Chemistry chemistry(root);
        if(argc>1 && std::string(argv[1])!="--serve") {
            auto result=engine.predict(read_file(fs::path(argv[1])),false);
            chemistry.enrich(result);
            std::cout<<result.dump(2)<<"\n";
            return 0;
        }
        httplib::Server server;
        server.new_task_queue=[] {return new httplib::ThreadPool(4);};
        server.set_payload_max_length(10*1024*1024+65536);
        server.Get("/",[&](const httplib::Request&,httplib::Response& res){
            res.set_content(read_file(root/L"static"/L"index.html"),"text/html; charset=utf-8");
        });
        server.set_mount_point("/static",(root/L"static").string());
        server.Get("/api/health",[&](const httplib::Request&,httplib::Response& res){
            json formats=chemistry.ready?chemistry.health.at("formats"):json{"smiles","json"};
            json capabilities={{"chemistry",chemistry.ready},{"split",true},{"formats",formats}};
            json status={{"status","ready"},{"device","cpu"},{"model","molparser-native"},{"capabilities",capabilities}};
            res.set_content(status.dump(),"application/json");
        });
        server.Post("/api/predict",[&](const httplib::Request& req,httplib::Response& res){
            try {
                if(!req.has_file("file")) throw std::runtime_error("Missing image file.");
                auto file=req.get_file_value("file");
                bool clean=req.has_param("clean") && req.get_param_value("clean")=="true";
                bool split=req.has_param("split") && req.get_param_value("split")=="true";
                auto result=engine.predict(file.content,clean,split);
                chemistry.enrich(result);
                res.set_content(result.dump(),"application/json");
            } catch(const std::exception& e) {
                res.status=400; res.set_content(json{{"error",e.what()}}.dump(),"application/json");
            }
        });
        server.Get("/api/export",[&](const httplib::Request& req,httplib::Response& res){
            auto smiles=req.get_param_value("smiles"), format=req.get_param_value("format");
            try {
                if(chemistry.ready) {
                    auto result=chemistry.call({{"op","export"},{"smiles",smiles},{"format",format}});
                    res.set_content(unbase64(result.at("data").get<std::string>()),"application/octet-stream");
                } else if(format=="smiles") res.set_content(smiles+"\n","text/plain");
                else if(format=="json") res.set_content(json{{"smiles",smiles}}.dump(),"application/json");
                else throw std::runtime_error("Chemistry component is unavailable.");
            } catch(const std::exception& e) {
                res.status=422;res.set_content(json{{"error",e.what()}}.dump(),"application/json");
            }
        });
        server.Get(R"(/api/render/([^/]+))",[&](const httplib::Request& req,httplib::Response& res){
            try {
                if(!chemistry.ready) throw std::runtime_error("Chemistry component is unavailable.");
                bool svg=req.matches[1].str().ends_with(".svg");
                auto data=chemistry.call({{"op","render"},{"smiles",req.get_param_value("smiles")},
                                          {"format",svg?"svg":"png"}});
                res.set_content(unbase64(data.at("data").get<std::string>()),svg?"image/svg+xml":"image/png");
            } catch(const std::exception& e) {res.status=400;res.set_content(e.what(),"text/plain");}
        });
        server.Post("/api/clipboard",[&](const httplib::Request& req,httplib::Response& res){
            try {
                auto body=json::parse(req.body);
                if(body.contains("text") && body["text"].is_string()) {
                    set_clipboard_text(body["text"].get<std::string>());
                    res.set_content(json{{"ok",true}}.dump(),"application/json");
                    return;
                }
                if(!chemistry.ready) throw std::runtime_error("Chemistry component is unavailable.");
                body["op"]="clipboard";
                auto payload=chemistry.call(body);
                set_clipboard(payload);
                res.set_content(json{{"ok",true}}.dump(),"application/json");
            } catch(const std::exception& e) {
                res.status=422;res.set_content(json{{"ok",false},{"error",e.what()}}.dump(),"application/json");
            }
        });
        int port=argc>2?std::stoi(argv[2]):8001;
        std::cout<<"MolParser native listening at http://127.0.0.1:"<<port<<"\n";
        if(!server.listen("127.0.0.1",port)) throw std::runtime_error("Could not bind the requested port.");
    } catch(const std::exception& e) {std::cerr<<"MolParser: "<<e.what()<<"\n";return 1;}
}
