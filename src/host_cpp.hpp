#pragma once

// Explicit vendor C++ backend. No retry after GPU diagnostics and no injection
// of the GPU marker headers or the subset's __cplusplus definition.
namespace host_cpp {
namespace fs = std::filesystem;

#ifdef _WIN32
// _spawnv joins argv with spaces. Quote each argument for the CRT parser,
// including doubled backslashes before a closing or embedded quote.
static std::string quote_crt_arg(const std::string& arg) {
    std::string result="\"";
    size_t slashes=0;
    for (char c:arg) {
        if (c=='\\') { ++slashes; continue; }
        result.append(c=='"' ? 2*slashes+1 : slashes,'\\');
        slashes=0;
        result+=c;
    }
    result.append(2*slashes,'\\');
    return result+'"';
}
#endif

static int invoke(std::vector<std::string>& args) {
#ifdef _WIN32
    std::vector<const char*> argv;
    for (auto& s:args) { s=quote_crt_arg(s); argv.push_back(s.c_str()); }
    argv.push_back(nullptr);
    int rc=(int)_spawnvp(_P_WAIT,"cl.exe",argv.data());
    if (rc<0) perror("gpucc: cl.exe (use an x64 MSVC developer shell)");
    return rc;
#else
    std::vector<char*> argv;
    for (auto& s:args) argv.push_back(s.data());
    argv.push_back(nullptr);
    pid_t pid=fork();
    if (pid<0) { perror("gpucc: fork"); return 1; }
    if (!pid) { execvp(argv[0],argv.data()); perror("gpucc: c++"); _exit(127); }
    int status;
    while (waitpid(pid,&status,0)<0) if (errno!=EINTR) { perror("gpucc: waitpid"); return 1; }
    return WIFEXITED(status)?WEXITSTATUS(status):1;
#endif
}

struct Stage {
    fs::path path;
    ~Stage() { std::error_code ec; fs::remove_all(path,ec); }
};

static int compile(const CliOpts& opt) try {
    const bool object=opt.compile_only || has_suffix(opt.out_file,".obj") || has_suffix(opt.out_file,".o");
    if (!opt.emit_archive.empty() || !opt.out_dir.empty() || opt.nostdinc ||
        (object && (!opt.link_inputs.empty() || !opt.link_flags.empty())) ||
        (opt.cpp_std!="c++17" && opt.cpp_std!="c++20" && opt.cpp_std!="c++23")) {
        fprintf(stderr,"gpucc: unsupported host C++ option combination\n");
        return 1;
    }
#ifdef _WIN32
    const auto pid=_getpid();
    const char* executable="a.exe";
#else
    const auto pid=getpid();
    const char* executable="a.out";
#endif
    fs::path source=fs::absolute(opt.inputs.front());
    fs::path out=opt.out_file;
    if (out.empty()) out=object?source.filename().replace_extension(object_suffix):fs::path(executable);
    out=fs::absolute(out);
    std::error_code ec;
    if (fs::equivalent(source,out,ec)) {
        fprintf(stderr,"gpucc: refusing to overwrite source\n"); return 1;
    }
    for (auto& input:opt.link_inputs) if (fs::equivalent(input,out,ec)) {
        fprintf(stderr,"gpucc: refusing to overwrite link input\n"); return 1;
    }
    // Keep staging on the destination file system so publication is one rename.
    auto dir=out.parent_path()/(".gpucc-cxx-"+std::to_string(pid));
    if (!fs::create_directory(dir)) {
        fprintf(stderr,"gpucc: staging directory already exists\n"); return 1;
    }
    Stage stage{dir};
    auto artifact=dir/(object?"unit.obj":executable);
#ifdef _WIN32
    std::vector<std::string> args={"cl.exe","/nologo","/EHsc","/MT","/O2","/permissive-",
        "/Zc:__cplusplus","/std:"+(opt.cpp_std=="c++23"?std::string("c++latest"):opt.cpp_std),
        "/Fo"+(dir/"unit.obj").string()};
    if (object) args.push_back("/c");
    else args.push_back("/Fe"+artifact.string());
    // /FI otherwise searches relative to the input source first. Respect
    // an explicit path from the invocation directory and retain header lookup.
    for (auto& f:opt.force_includes)
        args.push_back("/FI"+(fs::is_regular_file(f)?fs::absolute(f).string():f));
#else
    std::vector<std::string> args={"c++","-O2","-std="+opt.cpp_std,"-o",artifact.string()};
    if (object) args.push_back("-c");
    for (auto& f:opt.force_includes) { args.push_back("-include"); args.push_back(f); }
#endif
    for (auto& d:opt.inc_dirs) args.push_back("-I"+d);
    for (auto& d:opt.defines) args.push_back("-D"+d);
#ifdef _WIN32
    // /TP would also reinterpret explicit .obj and .lib inputs as source.
    args.push_back("/Tp"+source.string());
#else
    args.push_back(source.string());
#endif
    for (auto& f:opt.link_inputs) args.push_back(fs::absolute(f).string());
    for (auto& f:opt.link_flags) args.push_back(f);
    if (opt.profile) fprintf(stderr,"gpucc: host C++ backend (%s)\n",args.front().c_str());
    if (invoke(args)!=0) return 1;
    fs::rename(artifact,out);
    return 0;
} catch (const fs::filesystem_error& e) {
    fprintf(stderr,"gpucc: host C++: %s\n",e.what());
    return 1;
}
} // namespace host_cpp
